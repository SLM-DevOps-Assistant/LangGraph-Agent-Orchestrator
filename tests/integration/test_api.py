"""End-to-end integration tests for the FastAPI gateway + compiled LangGraph orchestrator."""

from __future__ import annotations

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.config import Settings
from app.main import create_app
from tests.conftest import FakeLLMClient, FakeMCPClient


def test_health_and_agent_catalog(test_settings: Settings) -> None:
    app = create_app(
        settings=test_settings,
        llm_client=FakeLLMClient([]),
        mcp_client=FakeMCPClient(),
    )

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        h_body = health.json()
        assert h_body["status"] == "ok"
        assert "code_analyst" in h_body["registered_agents"]

        catalog = client.get("/api/v1/agents")
        assert catalog.status_code == 200
        c_body = catalog.json()
        assert c_body["count"] == 4
        by_name = {agent["name"]: agent for agent in c_body["agents"]}
        assert "code_analyst" in by_name
        assert "documentation_agent" in by_name
        assert "test_debug_agent" in by_name
        assert "devops_agent" in by_name
        assert set(by_name["code_analyst"]["allowed_tools"]) == {
            "get_repository_tree",
            "get_file_contents",
            "search_code",
            "get_commit",
            "list_pull_requests",
            "pull_request_read",
            "actions_list",
            "actions_get",
            "get_job_logs",
            "run_static_analysis",
            "run_repository_tests",
        }
        assert set(by_name["documentation_agent"]["allowed_tools"]) == {
            "get_repository_tree",
            "get_file_contents",
            "search_code",
            "get_commit",
            "list_pull_requests",
            "pull_request_read",
            "present_document_artifact",
            "create_branch",
            "create_or_update_file",
            "create_pull_request",
        }


def test_orchestrate_routes_to_code_analyst_and_executes_review(test_settings: Settings) -> None:
    fake_llm = FakeLLMClient(
        [
            # 1. Supervisor router classification
            AIMessage(
                content='{"agent": "code_analyst", "reason": "User requested a GitHub repository code review."}'
            ),
            # 2. CodeAnalyst first pass -> inspects repo tree
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_tree_1",
                        "name": "get_repository_tree",
                        "args": {"owner": "octocat", "repo": "Hello-World", "recursive": True},
                    }
                ],
            ),
            # 3. CodeAnalyst second pass -> reads README.md
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_file_1",
                        "name": "get_file_contents",
                        "args": {"owner": "octocat", "repo": "Hello-World", "path": "README.md"},
                    }
                ],
            ),
            # 4. CodeAnalyst final review
            AIMessage(content="## Overview\nSimple Hello-World repo. No critical issues found."),
        ]
    )
    fake_mcp = FakeMCPClient(
        outputs={
            "get_repository_tree": '{"tree": [{"path": "README.md"}]}',
            "get_file_contents": "### README\nHello World!",
        }
    )

    app = create_app(settings=test_settings, llm_client=fake_llm, mcp_client=fake_mcp)

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/chat",
            json={
                "thread_id": "thread-101",
                "prompt": "Please review https://github.com/octocat/Hello-World",
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["thread_id"] == "thread-101"
    assert body["selected_agent"] == "code_analyst"
    assert body["tool_calls_made"] == 2
    assert "No critical issues found" in body["response"]


def test_orchestrate_falls_back_on_unmatched_prompt(test_settings: Settings) -> None:
    fake_llm = FakeLLMClient(
        [
            AIMessage(
                content='{"agent": "fallback", "reason": "Weather lookup is outside available agents."}'
            )
        ]
    )
    app = create_app(settings=test_settings, llm_client=fake_llm, mcp_client=FakeMCPClient())

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/chat",
            json={
                "thread_id": "thread-202",
                "prompt": "What is the weather in Tokyo?",
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["selected_agent"] == "fallback"
    assert body["tool_calls_made"] == 0
    assert "code_analyst" in body["response"]


def test_orchestrate_rejects_unknown_explicit_target_agent(test_settings: Settings) -> None:
    app = create_app(
        settings=test_settings,
        llm_client=FakeLLMClient([]),
        mcp_client=FakeMCPClient(),
    )

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/orchestrate",
            json={
                "thread_id": "thread-303",
                "prompt": "Generate unit tests",
                "target_agent": "test_generator",
            },
        )

    assert resp.status_code == 404
    assert resp.json()["error"] == "AgentNotFoundError"


def test_multi_agent_handoff_runs_code_analyst_then_documentation_agent(
    test_settings: Settings,
) -> None:
    fake_llm = FakeLLMClient(
        [
            # 1. Supervisor plans sequential handoff
            AIMessage(
                content=(
                    '{"agents": ["code_analyst", "documentation_agent"], '
                    '"reason": "PR needs both code audit and documentation drift check."}'
                )
            ),
            # 2. CodeAnalyst inspects PR diff
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_pr_1",
                        "name": "pull_request_read",
                        "args": {
                            "method": "get_diff",
                            "owner": "JunaidUthman",
                            "repo": "slm-code-analyst-test-repo",
                            "pullNumber": 1,
                        },
                    }
                ],
            ),
            # 3. CodeAnalyst finishes its review
            AIMessage(content="Found a division-by-zero edge case in `calculate_tax`."),
            # 4. DocumentationAgent inspects README.md after receiving CodeAnalyst context
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_doc_1",
                        "name": "get_file_contents",
                        "args": {
                            "owner": "JunaidUthman",
                            "repo": "slm-code-analyst-test-repo",
                            "path": "README.md",
                        },
                    }
                ],
            ),
            # 5. DocumentationAgent finishes doc-drift report
            AIMessage(content="`README.md` is outdated and missing docs for `calculate_tax`."),
        ]
    )
    fake_mcp = FakeMCPClient(
        outputs={
            "pull_request_read": "+def calculate_tax(amount, rate): return amount / rate",
            "get_file_contents": "# Test Repo\nOld docs.",
        }
    )

    app = create_app(settings=test_settings, llm_client=fake_llm, mcp_client=fake_mcp)

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/chat",
            json={
                "thread_id": "handoff-thread-1",
                "prompt": "Review PR #1 on https://github.com/JunaidUthman/slm-code-analyst-test-repo for bugs and flag outdated docs",
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["selected_agent"] == "code_analyst,documentation_agent"
    assert body["tool_calls_made"] == 2
    assert "## Code Analyst Agent" in body["response"]
    assert "## Documentation Agent" in body["response"]
    assert "division-by-zero" in body["response"]
    assert "missing docs for `calculate_tax`" in body["response"]


def test_docs_commit_endpoint_enforces_oauth_and_commits_readme(test_settings: Settings) -> None:
    import asyncio

    from app.infrastructure.token_store import GitHubTokenRecord, InMemoryTokenStore

    store = InMemoryTokenStore()
    fake_mcp = FakeMCPClient(
        outputs={
            "create_branch": '{"ref": "refs/heads/docs/update-readme"}',
            "get_file_contents": "successfully downloaded text file (SHA: 1111111111111111111111111111111111111111)",
            "create_or_update_file": '{"commit": {"html_url": "https://github.com/JunaidUthman/demo/commit/abc123"}}',
            "create_pull_request": '{"html_url": "https://github.com/JunaidUthman/demo/pull/2"}',
        }
    )
    app = create_app(
        settings=test_settings,
        llm_client=FakeLLMClient([]),
        mcp_client=fake_mcp,
        token_store=store,
    )

    with TestClient(app) as client:
        # 1. Refuses non-documentation path
        bad_path = client.post(
            "/api/v1/docs/commit",
            json={
                "user_id": "u1",
                "owner": "JunaidUthman",
                "repo": "demo",
                "path": "src/app.py",
                "content": "bad",
            },
        )
        assert bad_path.status_code == 403

        # 2. Refuses unauthenticated user
        no_auth = client.post(
            "/api/v1/docs/commit",
            json={
                "user_id": "u1",
                "owner": "JunaidUthman",
                "repo": "demo",
                "path": "README.md",
                "content": "# Demo",
            },
        )
        assert no_auth.status_code == 401

        # 3. Succeeds once OAuth token is stored
        asyncio.run(
            store.save_token(
                "u1",
                GitHubTokenRecord(access_token="gho_live_token", login="JunaidUthman"),
            )
        )
        ok = client.post(
            "/api/v1/docs/commit",
            json={
                "user_id": "u1",
                "owner": "JunaidUthman",
                "repo": "demo",
                "path": "README.md",
                "content": "# Demo\nUpdated!",
                "branch": "docs/update-readme",
                "base_branch": "main",
                "create_new_branch": True,
                "open_pr": True,
                "commit_message": "update readme documentation",
            },
        )

    assert ok.status_code == 200
    body = ok.json()
    assert body["committed"] is True
    assert body["commit_url"] == "https://github.com/JunaidUthman/demo/commit/abc123"
    assert body["pr_url"] == "https://github.com/JunaidUthman/demo/pull/2"
    # Verify write tools passed readonly=False and auto-fetched existing SHA
    write_call = next(c for c in fake_mcp.calls if c["tool_name"] == "create_or_update_file")
    assert write_call["readonly"] is False
    assert write_call["arguments"]["sha"] == "1111111111111111111111111111111111111111"


def test_changes_commit_endpoint_pushes_multiple_files_atomically(test_settings: Settings) -> None:
    import asyncio

    from app.infrastructure.token_store import GitHubTokenRecord, InMemoryTokenStore

    store = InMemoryTokenStore()
    fake_mcp = FakeMCPClient(
        outputs={
            "create_branch": '{"ref": "refs/heads/test/add-tests"}',
            "push_files": '{"commit": {"html_url": "https://github.com/JunaidUthman/demo/commit/999aaa"}}',
            "create_pull_request": '{"html_url": "https://github.com/JunaidUthman/demo/pull/7"}',
        }
    )
    app = create_app(
        settings=test_settings,
        llm_client=FakeLLMClient([]),
        mcp_client=fake_mcp,
        token_store=store,
    )

    with TestClient(app) as client:
        # 1. Blocks protected workflow path
        blocked = client.post(
            "/api/v1/changes/commit",
            json={
                "user_id": "u1",
                "owner": "JunaidUthman",
                "repo": "demo",
                "files": [{"path": ".github/workflows/ci.yml", "content": "name: bad"}],
            },
        )
        assert blocked.status_code == 403

        # 2. Requires OAuth
        unauth = client.post(
            "/api/v1/changes/commit",
            json={
                "user_id": "u1",
                "owner": "JunaidUthman",
                "repo": "demo",
                "files": [{"path": "tests/test_app.py", "content": "def test_x(): assert True"}],
            },
        )
        assert unauth.status_code == 401

        # 3. Commits multiple files in one atomic push_files call + opens PR
        asyncio.run(
            store.save_token(
                "u1",
                GitHubTokenRecord(access_token="gho_live_token", login="JunaidUthman"),
            )
        )
        ok = client.post(
            "/api/v1/changes/commit",
            json={
                "user_id": "u1",
                "owner": "JunaidUthman",
                "repo": "demo",
                "branch": "test/add-tests",
                "base_branch": "main",
                "create_new_branch": True,
                "open_pr": True,
                "commit_message": "fix discount bug and add regression tests",
                "files": [
                    {"path": "src/app.py", "content": "def apply_discount(p, d): return p * (1 - d/100)"},
                    {"path": "tests/test_app.py", "content": "def test_discount(): assert True"},
                ],
            },
        )

    assert ok.status_code == 200
    body = ok.json()
    assert body["committed"] is True
    assert body["files_committed"] == ["src/app.py", "tests/test_app.py"]
    assert body["commit_url"] == "https://github.com/JunaidUthman/demo/commit/999aaa"
    assert body["pr_url"] == "https://github.com/JunaidUthman/demo/pull/7"
    push_call = next(c for c in fake_mcp.calls if c["tool_name"] == "push_files")
    assert push_call["readonly"] is False
    assert len(push_call["arguments"]["files"]) == 2

    # 4. Allows DevOps workflow files ONLY when explicit allow_workflows=True is provided
    with TestClient(app) as client:
        ok_wf = client.post(
            "/api/v1/changes/commit",
            json={
                "user_id": "u1",
                "owner": "JunaidUthman",
                "repo": "demo",
                "branch": "devops/add-ci",
                "base_branch": "main",
                "create_new_branch": True,
                "open_pr": True,
                "allow_workflows": True,
                "commit_message": "add validated github actions ci workflow",
                "files": [
                    {"path": "Dockerfile", "content": "FROM python:3.12-slim\n"},
                    {"path": ".github/workflows/ci.yml", "content": "name: CI\non: push\n"},
                ],
            },
        )
    assert ok_wf.status_code == 200
    assert ok_wf.json()["files_committed"] == ["Dockerfile", ".github/workflows/ci.yml"]
