"""Tests for cloud-mode GitHub authentication, signed HttpOnly cookies, and user isolation."""

from __future__ import annotations

import time
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.config import Settings
from app.core.session import SessionManager, SessionUser
from app.infrastructure.token_store import InMemoryTokenStore
from app.main import create_app
from tests.conftest import FakeLLMClient, FakeMCPClient


def _cloud_settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "checkpointer_backend": "memory",
        "auth_mode": "github",
        "environment": "production",
        "frontend_url": "https://app.example.com",
        "github_oauth_client_id": "gh_client_id",
        "github_oauth_client_secret": "gh_client_secret",
        "github_oauth_callback_url": "https://app.example.com/api/v1/auth/github/callback",
        "token_encryption_key": "super-secret-cloud-signing-key",
    }
    defaults.update(overrides)
    return Settings(**defaults)


def test_session_manager_roundtrip_tamper_and_expiry() -> None:
    manager = SessionManager(secret="my-signing-secret", ttl_seconds=3600, secure=True)
    user = manager.issue_user(
        user_id="github:42",
        login="octocat",
        avatar_url="https://avatars.githubusercontent.com/u/42",
    )
    cookie = manager.sign(user)

    verified = manager.verify(cookie)
    assert verified == user

    # Tampering with payload or signature must fail verification
    payload_part, sig_part = cookie.split(".", 1)
    assert manager.verify(f"{payload_part}.tampered") is None
    assert manager.verify(f"tampered.{sig_part}") is None

    # Expired cookie must be rejected
    expired_user = SessionUser(user_id="github:42", login="octocat", avatar_url=None, exp=int(time.time()) - 10)
    assert manager.verify(manager.sign(expired_user)) is None


def test_cloud_mode_blocks_unauthenticated_requests() -> None:
    app = create_app(
        settings=_cloud_settings(),
        llm_client=FakeLLMClient([]),
        mcp_client=FakeMCPClient(),
        token_store=InMemoryTokenStore(encryption_key="super-secret-cloud-signing-key"),
    )

    with TestClient(app) as client:
        # Discovery endpoint stays public
        session_resp = client.get("/api/v1/auth/session")
        assert session_resp.status_code == 200
        assert session_resp.json()["auth_mode"] == "github"
        assert session_resp.json()["authenticated"] is False

        assert client.get("/api/v1/agents").status_code == 200

        # Protected endpoints strictly enforce 401 in cloud mode (even if spoofed user_id is supplied)
        assert client.get("/api/v1/auth/github/status?user_id=attacker").status_code == 401
        assert client.get("/api/v1/auth/gitlab/status?user_id=attacker").status_code == 401
        assert (
            client.post(
                "/api/v1/chat",
                json={"thread_id": "t-1", "prompt": "hi", "user_id": "attacker"},
            ).status_code
            == 401
        )
        assert (
            client.post(
                "/api/v1/docs/commit",
                json={
                    "user_id": "attacker",
                    "owner": "o",
                    "repo": "r",
                    "content": "# hi",
                },
            ).status_code
            == 401
        )


def test_cloud_github_login_cookie_isolation_and_logout() -> None:
    store = InMemoryTokenStore(encryption_key="super-secret-cloud-signing-key")
    llm = FakeLLMClient(
        [
            AIMessage(content='{"agent": "documentation_agent", "reason": "Explain README."}'),
            AIMessage(content="Alice's isolated summary."),
            AIMessage(content='{"agent": "documentation_agent", "reason": "Explain README."}'),
            AIMessage(content="Bob's isolated summary."),
        ]
    )
    app = create_app(
        settings=_cloud_settings(),
        llm_client=llm,
        mcp_client=FakeMCPClient(),
        token_store=store,
    )

    with TestClient(app, base_url="https://testserver") as alice_client, TestClient(
        app, base_url="https://testserver"
    ) as bob_client:
        # 1. Login does NOT require user_id in cloud mode
        login_resp = alice_client.get("/api/v1/auth/github/login", follow_redirects=False)
        assert login_resp.status_code == 302
        state = login_resp.headers["location"].split("state=")[1].split("&")[0]

        token_resp = MagicMock()
        token_resp.json.return_value = {"access_token": "gho_alice_token", "scope": "repo,read:org"}
        profile_resp = MagicMock()
        profile_resp.status_code = 200
        profile_resp.json.return_value = {
            "id": 1001,
            "login": "alice",
            "avatar_url": "https://avatars.githubusercontent.com/u/1001",
        }
        mock_http = AsyncMock()
        mock_http.post.return_value = token_resp
        mock_http.get.return_value = profile_resp
        mock_http.__aenter__.return_value = mock_http

        with patch("app.api.v1.endpoints.auth.httpx.AsyncClient", return_value=mock_http):
            cb_resp = alice_client.get(
                f"/api/v1/auth/github/callback?code=code_alice&state={state}",
                follow_redirects=False,
            )

        assert cb_resp.status_code == 302
        set_cookie = cb_resp.headers.get("set-cookie", "")
        assert "slm_session=" in set_cookie
        assert "HttpOnly" in set_cookie
        assert "Secure" in set_cookie

        # 2. Session & status resolve canonical github:1001 (ignoring any spoofed query user_id)
        sess = alice_client.get("/api/v1/auth/session")
        assert sess.status_code == 200
        assert sess.json()["authenticated"] is True
        assert sess.json()["user"]["user_id"] == "github:1001"
        assert sess.json()["user"]["login"] == "alice"

        gh_status = alice_client.get("/api/v1/auth/github/status?user_id=spoofed-bob")
        assert gh_status.status_code == 200
        assert gh_status.json()["login"] == "alice"

        # 3. Chat overrides spoofed body.user_id and isolates thread history per user
        chat_alice = alice_client.post(
            "/api/v1/chat",
            json={"thread_id": "shared-name", "prompt": "Explain README", "user_id": "spoofed-bob"},
        )
        assert chat_alice.status_code == 200
        assert chat_alice.json()["thread_id"] == "shared-name"
        assert chat_alice.json()["response"] == "Alice's isolated summary."

        # Checkpointer key must be scoped to github:1001, not raw "shared-name" or "spoofed-bob"
        alice_state = app.state.graph.get_state({"configurable": {"thread_id": "github:1001:shared-name"}})
        assert len(alice_state.values["messages"]) >= 2
        assert app.state.graph.get_state({"configurable": {"thread_id": "shared-name"}}).values == {}

        # 4. Authenticate a second user Bob with the same thread_id "shared-name" -> completely isolated
        bob_login = bob_client.get("/api/v1/auth/github/login", follow_redirects=False)
        bob_state = bob_login.headers["location"].split("state=")[1].split("&")[0]
        bob_profile = MagicMock()
        bob_profile.status_code = 200
        bob_profile.json.return_value = {"id": 2002, "login": "bob", "avatar_url": None}
        mock_http_bob = AsyncMock()
        mock_http_bob.post.return_value = MagicMock(
            json=MagicMock(return_value={"access_token": "gho_bob_token", "scope": "repo"})
        )
        mock_http_bob.get.return_value = bob_profile
        mock_http_bob.__aenter__.return_value = mock_http_bob

        with patch("app.api.v1.endpoints.auth.httpx.AsyncClient", return_value=mock_http_bob):
            bob_client.get(
                f"/api/v1/auth/github/callback?code=code_bob&state={bob_state}",
                follow_redirects=False,
            )

        chat_bob = bob_client.post(
            "/api/v1/chat",
            json={"thread_id": "shared-name", "prompt": "Explain README"},
        )
        assert chat_bob.status_code == 200
        bob_checkpoint = app.state.graph.get_state({"configurable": {"thread_id": "github:2002:shared-name"}})
        bob_text = " ".join(str(m.content) for m in bob_checkpoint.values["messages"])
        assert "Alice's isolated summary." not in bob_text

        # 5. Logout clears session cookie and revokes stored token
        logout_resp = alice_client.post("/api/v1/auth/logout")
        assert logout_resp.status_code == 200
        assert alice_client.get("/api/v1/auth/session").json()["authenticated"] is False
        assert (
            alice_client.post(
                "/api/v1/chat", json={"thread_id": "shared-name", "prompt": "hi"}
            ).status_code
            == 401
        )
