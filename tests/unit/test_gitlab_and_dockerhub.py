"""Unit tests for GitLab parity, GitHub/GitLab Issues, and Public Read-Only Docker Hub routing."""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import HumanMessage

from app.agents.code_analyst.tools import get_code_analyst_tools
from app.agents.devops.tools import get_devops_tools
from app.agents.shared_tools import detect_vcs_provider
from app.api.v1.endpoints.auth import gitlab_token_key
from app.config import Settings
from app.infrastructure.mcp_client import HTTPMCPClient
from app.infrastructure.token_store import GitHubTokenRecord, InMemoryTokenStore
from app.main import create_app
from tests.conftest import FakeLLMClient, FakeMCPClient


def test_detect_vcs_provider_and_dynamic_tool_scoping() -> None:
    assert detect_vcs_provider([HumanMessage(content="Review https://github.com/octocat/Hello-World")]) == "github"
    assert detect_vcs_provider([HumanMessage(content="Review https://gitlab.com/group/demo")]) == "gitlab"
    assert detect_vcs_provider([HumanMessage(content="Inspect merge request !3")]) == "gitlab"

    gh_names = {t["function"]["name"] for t in get_code_analyst_tools("github")}
    gl_names = {t["function"]["name"] for t in get_code_analyst_tools("gitlab")}
    assert "list_issues" in gh_names and "gitlab_list_issues" not in gh_names
    assert "gitlab_list_issues" in gl_names and "list_issues" not in gl_names
    assert "run_static_analysis" in gh_names and "run_static_analysis" in gl_names

    devops_gl = {t["function"]["name"] for t in get_devops_tools("gitlab")}
    assert {"dockerhub_search_images", "dockerhub_list_tags", "dockerhub_get_repository"}.issubset(devops_gl)
    assert "gitlab_push_files" in devops_gl and "push_files" not in devops_gl


@pytest.mark.asyncio
async def test_mcp_client_never_sends_auth_header_to_dockerhub_but_forwards_to_gitlab(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    captured: list[tuple[str, dict[str, str], dict]] = []

    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"success": True, "result": {"status": "ok"}}

    async def _fake_post(self, url: str, json: dict, headers: dict):  # type: ignore[no-untyped-def]
        captured.append((url, dict(headers), json))
        return _FakeResp()

    monkeypatch.setattr(httpx.AsyncClient, "post", _fake_post)

    client = HTTPMCPClient(Settings(integrations_mcp_url="http://integrations-mcp:8084"))

    await client.execute_tool(
        "dockerhub_list_tags",
        {"repository": "python"},
        allowed_tools={"dockerhub_list_tags"},
        agent_name="devops_agent",
        auth_token="should_never_be_forwarded",
        readonly=True,
    )
    await client.execute_tool(
        "gitlab_list_issues",
        {"project_path": "group/repo"},
        allowed_tools={"gitlab_list_issues"},
        agent_name="code_analyst",
        auth_token="glpat_user_oauth_token",
        readonly=True,
    )

    assert len(captured) == 2
    dh_url, dh_headers, _ = captured[0]
    gl_url, gl_headers, _ = captured[1]
    assert dh_url == "http://integrations-mcp:8084/tools/execute"
    assert "Authorization" not in dh_headers
    assert gl_url == "http://integrations-mcp:8084/tools/execute"
    assert gl_headers["Authorization"] == "Bearer glpat_user_oauth_token"
    assert gl_headers["X-MCP-Readonly"] == "true"


def test_gitlab_oauth_status_and_atomic_mr_commit(test_settings: Settings) -> None:
    store = InMemoryTokenStore()
    fake_mcp = FakeMCPClient(
        outputs={
            "gitlab_create_branch": '{"branch": "devops/ci"}',
            "gitlab_push_files": '{"committed": true, "web_url": "https://gitlab.com/group/demo/-/commit/abc"}',
            "gitlab_create_merge_request": '{"created": true, "web_url": "https://gitlab.com/group/demo/-/merge_requests/4"}',
        }
    )
    app = create_app(
        settings=test_settings,
        llm_client=FakeLLMClient([]),
        mcp_client=fake_mcp,
        token_store=store,
    )

    with TestClient(app) as client:
        st1 = client.get("/api/v1/auth/gitlab/status", params={"user_id": "u1"})
        assert st1.status_code == 200
        assert st1.json()["connected"] is False

        # Save GitLab token under namespaced key
        asyncio.run(
            store.save_token(
                gitlab_token_key("u1"),
                GitHubTokenRecord(access_token="gl_oauth_tok", login="junaid_gl"),
            )
        )

        st2 = client.get("/api/v1/auth/gitlab/status", params={"user_id": "u1"})
        assert st2.json()["connected"] is True
        assert st2.json()["login"] == "junaid_gl"

        # Atomic commit + MR on GitLab
        res = client.post(
            "/api/v1/changes/commit",
            json={
                "user_id": "u1",
                "provider": "gitlab",
                "owner": "group",
                "repo": "demo",
                "branch": "devops/ci",
                "base_branch": "main",
                "create_new_branch": True,
                "open_pr": True,
                "commit_message": "add gitlab ci pipeline",
                "files": [{"path": ".gitlab-ci.yml", "content": "test:\n  script:\n    - echo ok\n"}],
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["committed"] is True
        assert body["pr_url"] == "https://gitlab.com/group/demo/-/merge_requests/4"

        disc = client.post("/api/v1/auth/gitlab/disconnect", params={"user_id": "u1"})
        assert disc.status_code == 200
        assert disc.json()["disconnected"] is True


def test_private_gitlab_repo_returns_gitlab_auth_provider_and_login_url(
    test_settings: Settings,
) -> None:
    from langchain_core.messages import AIMessage

    fake_llm = FakeLLMClient(
        [
            AIMessage(content='{"agents": ["code_analyst"], "reason": "GitLab repo review."}'),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_gl_priv",
                        "name": "gitlab_get_repository_tree",
                        "args": {"project_path": "myuser/private-proj"},
                    }
                ],
            ),
            AIMessage(content="Please click Connect GitLab to authorize access."),
        ]
    )
    fake_mcp = FakeMCPClient(
        outputs={
            "gitlab_get_repository_tree": '{"status": "error", "http_status": 404, "error": "GitLab API error (404): Project Not Found"}'
        }
    )
    app = create_app(settings=test_settings, llm_client=fake_llm, mcp_client=fake_mcp)

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/chat",
            json={
                "thread_id": "gl-priv-1",
                "user_id": "u-gl-1",
                "prompt": "Review https://gitlab.com/myuser/private-proj",
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["auth_required"] is True
    assert body["auth_provider"] == "gitlab"
    assert "/api/v1/auth/gitlab/login" in body["auth_url"]
