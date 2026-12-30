"""Tests for relational user/thread/message/audit persistence and per-user isolation."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.config import Settings
from app.infrastructure.database import PostgresDatabase
from app.infrastructure.token_store import InMemoryTokenStore
from app.main import create_app
from tests.conftest import FakeLLMClient, FakeMCPClient


def _cloud_db_settings() -> Settings:
    return Settings(
        checkpointer_backend="memory",
        auth_mode="github",
        environment="production",
        frontend_url="https://app.example.com",
        github_oauth_client_id="gh_client_id",
        github_oauth_client_secret="gh_client_secret",
        github_oauth_callback_url="https://app.example.com/api/v1/auth/github/callback",
        token_encryption_key="super-secret-cloud-signing-key",
    )


def _mock_github_oauth(client: TestClient, *, gh_id: int, login: str) -> None:
    login_resp = client.get("/api/v1/auth/github/login", follow_redirects=False)
    state = login_resp.headers["location"].split("state=")[1].split("&")[0]

    token_resp = MagicMock()
    token_resp.json.return_value = {"access_token": f"gho_{login}", "scope": "repo"}
    profile_resp = MagicMock()
    profile_resp.status_code = 200
    profile_resp.json.return_value = {"id": gh_id, "login": login, "avatar_url": None}

    mock_http = AsyncMock()
    mock_http.post.return_value = token_resp
    mock_http.get.return_value = profile_resp
    mock_http.__aenter__.return_value = mock_http

    with patch("app.api.v1.endpoints.auth.httpx.AsyncClient", return_value=mock_http):
        cb_resp = client.get(
            f"/api/v1/auth/github/callback?code=code_{login}&state={state}",
            follow_redirects=False,
        )
    assert cb_resp.status_code == 302


def test_resolved_database_url_switches_by_auth_mode() -> None:
    open_settings = Settings(auth_mode="none", default_database_url="postgresql+asyncpg://u:p@postgres:5432/db")
    assert open_settings.resolved_database_url == ""

    gh_settings = Settings(auth_mode="github", default_database_url="postgresql+asyncpg://u:p@postgres:5432/db")
    assert gh_settings.resolved_database_url == "postgresql+asyncpg://u:p@postgres:5432/db"

    explicit_settings = Settings(
        auth_mode="none",
        database_url="postgresql+asyncpg://custom:5432/db",
        default_database_url="postgresql+asyncpg://u:p@postgres:5432/db",
    )
    assert explicit_settings.resolved_database_url == "postgresql+asyncpg://custom:5432/db"


@pytest.mark.asyncio
async def test_postgres_repository_persists_cross_device_threads_and_audit_logs(tmp_path) -> None:
    db_file = tmp_path / "test.db"
    db = PostgresDatabase(f"sqlite+aiosqlite:///{db_file}")
    await db.init_schema()

    llm = FakeLLMClient(
        [
            AIMessage(content='{"agent": "documentation_agent", "reason": "Explain code."}'),
            AIMessage(content="Alice's stored markdown reply."),
            AIMessage(content='{"agent": "documentation_agent", "reason": "Explain code."}'),
            AIMessage(content="Bob's private reply."),
        ]
    )
    app = create_app(
        settings=_cloud_db_settings(),
        llm_client=llm,
        mcp_client=FakeMCPClient(),
        token_store=InMemoryTokenStore(encryption_key="super-secret-cloud-signing-key"),
        database=db,
    )

    try:
        with (
            TestClient(app, base_url="https://testserver") as alice,
            TestClient(app, base_url="https://testserver") as bob,
        ):
            # Unauthenticated threads & audit must fail with 401
            assert alice.get("/api/v1/threads").status_code == 401
            assert alice.get("/api/v1/audit").status_code == 401

            _mock_github_oauth(alice, gh_id=101, login="alice")
            _mock_github_oauth(bob, gh_id=202, login="bob")

            # Alice sends a prompt on thread_id="shared-id"
            res_alice = alice.post(
                "/api/v1/chat",
                json={"thread_id": "shared-id", "prompt": "Explain README.md"},
            )
            assert res_alice.status_code == 200

            # Bob also uses thread_id="shared-id"
            res_bob = bob.post(
                "/api/v1/chat",
                json={"thread_id": "shared-id", "prompt": "Explain Dockerfile"},
            )
            assert res_bob.status_code == 200

            # Alice's thread listing contains ONLY Alice's messages
            alice_threads = alice.get("/api/v1/threads")
            assert alice_threads.status_code == 200
            payload = alice_threads.json()
            assert payload["enabled"] is True
            assert len(payload["threads"]) == 1
            assert payload["threads"][0]["id"] == "shared-id"
            assert payload["threads"][0]["messages"][0]["content"] == "Explain README.md"
            assert payload["threads"][0]["messages"][1]["content"] == "Alice's stored markdown reply."

            # Bob's thread listing contains ONLY Bob's messages
            bob_threads = bob.get("/api/v1/threads").json()
            assert len(bob_threads["threads"]) == 1
            assert bob_threads["threads"][0]["messages"][0]["content"] == "Explain Dockerfile"
            assert "Alice" not in bob_threads["threads"][0]["messages"][1]["content"]

            # Audit trail captured login + chat with latency
            audit = alice.get("/api/v1/audit").json()
            events = [e["event_type"] for e in audit["events"]]
            assert "login" in events
            assert "chat" in events

            # Alice deleting shared-id does NOT delete Bob's thread
            assert alice.delete("/api/v1/threads/shared-id").json()["deleted"] is True
            assert alice.get("/api/v1/threads/shared-id").status_code == 404
            assert bob.get("/api/v1/threads/shared-id").status_code == 200
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_stateful_session_revocation_prevents_cookie_replay_and_supports_multi_device(tmp_path) -> None:
    db = PostgresDatabase(f"sqlite+aiosqlite:///{tmp_path / 'sessions.db'}")
    await db.init_schema()
    store = InMemoryTokenStore(encryption_key="super-secret-cloud-signing-key")
    app = create_app(
        settings=_cloud_db_settings(),
        llm_client=FakeLLMClient([]),
        mcp_client=FakeMCPClient(),
        token_store=store,
        database=db,
    )

    try:
        with (
            TestClient(app, base_url="https://testserver") as pc_client,
            TestClient(app, base_url="https://testserver") as phone_client,
        ):
            _mock_github_oauth(pc_client, gh_id=555, login="yahya")
            _mock_github_oauth(phone_client, gh_id=555, login="yahya")

            # Save the raw signed cookie values to simulate replay after logout
            pc_cookie = pc_client.cookies.get("slm_session")
            phone_cookie = phone_client.cookies.get("slm_session")
            assert pc_cookie and phone_cookie and pc_cookie != phone_cookie

            # Both devices are listed in /api/v1/auth/sessions
            sessions_resp = pc_client.get("/api/v1/auth/sessions")
            assert sessions_resp.status_code == 200
            assert len(sessions_resp.json()["sessions"]) == 2
            assert sum(1 for s in sessions_resp.json()["sessions"] if s["is_current"]) == 1

            # Signing out Phone revokes ONLY Phone; stolen Phone cookie replay is immediately 401
            assert phone_client.post("/api/v1/auth/logout").status_code == 200
            assert (
                phone_client.get(
                    "/api/v1/threads", cookies={"slm_session": phone_cookie}
                ).status_code
                == 401
            )

            # PC remains signed in AND OAuth token stays valid until last session logs out
            assert pc_client.get("/api/v1/threads").status_code == 200
            assert pc_client.get("/api/v1/auth/github/status").json()["connected"] is True

            # "Sign out all devices" revokes remaining PC session & OAuth token immediately
            logout_all = pc_client.post("/api/v1/auth/logout-all")
            assert logout_all.status_code == 200
            assert logout_all.json()["revoked_sessions"] == 1
            assert (
                pc_client.get(
                    "/api/v1/threads", cookies={"slm_session": pc_cookie}
                ).status_code
                == 401
            )
            assert await store.get_token("github:555") is None

            # Audit log recorded logout and logout_all
            events = await db.list_audit_logs("github:555", limit=20)
            event_types = [e["event_type"] for e in events]
            assert "logout" in event_types
            assert "logout_all" in event_types
    finally:
        await db.close()

