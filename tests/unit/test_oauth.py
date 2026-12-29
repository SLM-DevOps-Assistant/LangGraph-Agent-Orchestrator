"""Unit & endpoint tests for GitHub OAuth token store, CSRF flow, and private repo auth hints."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.config import Settings
from app.infrastructure.token_store import GitHubTokenRecord, InMemoryTokenStore
from app.main import create_app
from tests.conftest import FakeLLMClient, FakeMCPClient


@pytest.mark.asyncio
async def test_token_store_encrypts_and_roundtrips_records() -> None:
    store = InMemoryTokenStore(ttl_seconds=3600, encryption_key="super-secret-dev-passphrase")
    record = GitHubTokenRecord(
        access_token="gho_secret_oauth_token_123",
        login="octocat",
        avatar_url="https://avatars.githubusercontent.com/u/1",
        scopes="repo,read:org",
    )

    await store.save_token("user-1", record)

    # Underlying stored payload must be encrypted (never plaintext)
    raw_stored, _ = store._tokens["user-1"]
    assert raw_stored.startswith("enc:")
    assert "gho_secret_oauth_token_123" not in raw_stored

    loaded = await store.get_token("user-1")
    assert loaded == record

    await store.delete_token("user-1")
    assert await store.get_token("user-1") is None


@pytest.mark.asyncio
async def test_oauth_state_is_one_time_use() -> None:
    store = InMemoryTokenStore()
    state = await store.create_oauth_state("user-42", "http://localhost:3000")

    first = await store.consume_oauth_state(state)
    assert first is not None
    assert first.user_id == "user-42"

    # Replaying the same state must fail
    assert await store.consume_oauth_state(state) is None


def test_oauth_login_callback_status_and_disconnect() -> None:
    settings = Settings(
        checkpointer_backend="memory",
        github_oauth_client_id="client_id_123",
        github_oauth_client_secret="client_secret_456",
        github_oauth_callback_url="http://localhost:8000/api/v1/auth/github/callback",
        frontend_url="http://localhost:3000",
        token_encryption_key="test-key",
    )
    store = InMemoryTokenStore(encryption_key="test-key")
    app = create_app(
        settings=settings,
        llm_client=FakeLLMClient([]),
        mcp_client=FakeMCPClient(),
        token_store=store,
    )

    with TestClient(app) as client:
        # 1. Status initially disconnected
        status_resp = client.get("/api/v1/auth/github/status?user_id=user-abc")
        assert status_resp.status_code == 200
        assert status_resp.json()["connected"] is False
        assert status_resp.json()["oauth_configured"] is True

        # 2. Login redirects to GitHub with CSRF state
        login_resp = client.get(
            "/api/v1/auth/github/login?user_id=user-abc",
            follow_redirects=False,
        )
        assert login_resp.status_code == 302
        location = login_resp.headers["location"]
        assert "https://github.com/login/oauth/authorize?" in location
        state = location.split("state=")[1].split("&")[0]

        # 3. Callback exchanges code for token and fetches user profile
        token_mock_resp = MagicMock()
        token_mock_resp.json.return_value = {
            "access_token": "gho_live_oauth_token",
            "scope": "repo,read:org",
        }
        user_mock_resp = MagicMock()
        user_mock_resp.status_code = 200
        user_mock_resp.json.return_value = {
            "login": "JunaidUthman",
            "avatar_url": "https://avatars.githubusercontent.com/u/99",
        }

        mock_http = AsyncMock()
        mock_http.post.return_value = token_mock_resp
        mock_http.get.return_value = user_mock_resp
        mock_http.__aenter__.return_value = mock_http

        with patch("app.api.v1.endpoints.auth.httpx.AsyncClient", return_value=mock_http):
            cb_resp = client.get(
                f"/api/v1/auth/github/callback?code=gh_code_xyz&state={state}",
                follow_redirects=False,
            )

        assert cb_resp.status_code == 302
        assert "github_auth=connected" in cb_resp.headers["location"]
        assert "github_user=JunaidUthman" in cb_resp.headers["location"]

        # 4. Status is now connected
        connected_resp = client.get("/api/v1/auth/github/status?user_id=user-abc")
        assert connected_resp.status_code == 200
        assert connected_resp.json()["connected"] is True
        assert connected_resp.json()["login"] == "JunaidUthman"

        # 5. Disconnect revokes local token
        disc_resp = client.post("/api/v1/auth/github/disconnect?user_id=user-abc")
        assert disc_resp.status_code == 200
        assert disc_resp.json()["disconnected"] is True

        final_status = client.get("/api/v1/auth/github/status?user_id=user-abc")
        assert final_status.json()["connected"] is False


def test_private_repo_failure_triggers_auth_required_for_unauthenticated_user(
    test_settings: Settings,
) -> None:
    fake_llm = FakeLLMClient(
        [
            AIMessage(content='{"agent": "code_analyst", "reason": "Review private GitHub repo."}'),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_priv_1",
                        "name": "get_repository_tree",
                        "args": {"owner": "my-org", "repo": "secret-service"},
                    }
                ],
            ),
            AIMessage(
                content="This repository appears to be private. Please connect GitHub to authorize access."
            ),
        ]
    )
    fake_mcp = FakeMCPClient(
        outputs={"get_repository_tree": "MCP Tool Error: 404 Not Found - Repository not found"}
    )
    store = InMemoryTokenStore()
    app = create_app(
        settings=test_settings,
        llm_client=fake_llm,
        mcp_client=fake_mcp,
        token_store=store,
    )

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/chat",
            json={
                "thread_id": "priv-thread-1",
                "user_id": "user-unauth",
                "prompt": "Review https://github.com/my-org/secret-service",
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["auth_required"] is True
    assert body["auth_url"] == "/api/v1/auth/github/login?user_id=user-unauth"


def test_authenticated_user_token_is_injected_into_mcp_calls(test_settings: Settings) -> None:
    fake_llm = FakeLLMClient(
        [
            AIMessage(content='{"agent": "code_analyst", "reason": "Review private repo."}'),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_priv_2",
                        "name": "get_repository_tree",
                        "args": {"owner": "my-org", "repo": "secret-service"},
                    }
                ],
            ),
            AIMessage(content="## Overview\nPrivate repo reviewed successfully."),
        ]
    )
    fake_mcp = FakeMCPClient(
        outputs={"get_repository_tree": '{"tree": [{"path": "app.py"}]}'}
    )
    store = InMemoryTokenStore()

    app = create_app(
        settings=test_settings,
        llm_client=fake_llm,
        mcp_client=fake_mcp,
        token_store=store,
    )

    with TestClient(app) as client:
        import asyncio

        asyncio.run(
            store.save_token(
                "user-auth",
                GitHubTokenRecord(access_token="gho_user_private_token", login="alice"),
            )
        )
        resp = client.post(
            "/api/v1/chat",
            json={
                "thread_id": "priv-thread-2",
                "user_id": "user-auth",
                "prompt": "Review https://github.com/my-org/secret-service",
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["auth_required"] is False
    assert fake_mcp.calls[0]["auth_token"] == "gho_user_private_token"
