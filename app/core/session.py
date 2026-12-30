"""Signed HttpOnly session cookies backed by server-side session revocation in PostgreSQL."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from dataclasses import asdict, dataclass

from fastapi import HTTPException, Request, Response, status


@dataclass(frozen=True)
class SessionUser:
    """Server-verified authenticated user extracted from a signed session cookie."""

    user_id: str
    login: str
    avatar_url: str | None
    exp: int
    sid: str = ""


class SessionManager:
    """HMAC-SHA256 signer/verifier for HttpOnly session cookies paired with DB session IDs."""

    def __init__(
        self,
        *,
        secret: str,
        ttl_seconds: int = 86400 * 7,
        cookie_name: str = "slm_session",
        secure: bool = False,
    ) -> None:
        self._secret = hashlib.sha256(secret.encode("utf-8")).digest() if secret.strip() else b""
        self._ttl_seconds = ttl_seconds
        self.cookie_name = cookie_name
        self.secure = secure

    def issue_user(
        self,
        *,
        user_id: str,
        login: str,
        avatar_url: str | None = None,
        sid: str | None = None,
    ) -> SessionUser:
        """Build a SessionUser record with a unique session ID and expiration timestamp."""
        return SessionUser(
            user_id=user_id,
            login=login,
            avatar_url=avatar_url,
            exp=int(time.time()) + self._ttl_seconds,
            sid=sid or secrets.token_urlsafe(24),
        )

    def sign(self, user: SessionUser) -> str:
        """Serialize and HMAC-sign a SessionUser into a compact cookie value."""
        if not self._secret:
            raise RuntimeError("Session signing secret is empty.")
        payload_bytes = json.dumps(asdict(user), separators=(",", ":"), sort_keys=True).encode("utf-8")
        payload_b64 = base64.urlsafe_b64encode(payload_bytes).decode("ascii").rstrip("=")
        sig = hmac.new(self._secret, payload_b64.encode("ascii"), hashlib.sha256).digest()
        sig_b64 = base64.urlsafe_b64encode(sig).decode("ascii").rstrip("=")
        return f"{payload_b64}.{sig_b64}"

    def verify(self, token: str | None) -> SessionUser | None:
        """Validate signature and expiry of a session cookie value; return None on any mismatch."""
        if not token or not self._secret or "." not in token:
            return None
        try:
            payload_b64, sig_b64 = token.split(".", 1)
            expected_sig = hmac.new(
                self._secret, payload_b64.encode("ascii"), hashlib.sha256
            ).digest()
            expected_b64 = base64.urlsafe_b64encode(expected_sig).decode("ascii").rstrip("=")
            if not hmac.compare_digest(sig_b64, expected_b64):
                return None

            padded = payload_b64 + "=" * (-len(payload_b64) % 4)
            raw = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
            exp = int(raw["exp"])
            if exp <= int(time.time()):
                return None
            user_id = str(raw["user_id"]).strip()
            login = str(raw["login"]).strip()
            if not user_id or not login:
                return None
            avatar = raw.get("avatar_url")
            sid = str(raw.get("sid") or "").strip()
            return SessionUser(
                user_id=user_id,
                login=login,
                avatar_url=str(avatar) if avatar else None,
                exp=exp,
                sid=sid,
            )
        except Exception:
            return None

    def set_cookie(self, response: Response, user: SessionUser) -> None:
        """Attach an HttpOnly SameSite=Lax session cookie to an HTTP response."""
        response.set_cookie(
            key=self.cookie_name,
            value=self.sign(user),
            max_age=self._ttl_seconds,
            httponly=True,
            samesite="lax",
            secure=self.secure,
            path="/",
        )

    def clear_cookie(self, response: Response) -> None:
        """Remove the session cookie from the browser."""
        response.delete_cookie(
            key=self.cookie_name,
            httponly=True,
            samesite="lax",
            secure=self.secure,
            path="/",
        )


def extract_client_metadata(request: Request) -> tuple[str | None, str | None]:
    """Extract client IP (respecting X-Forwarded-For behind CloudFront/ALB) and User-Agent."""
    forwarded = request.headers.get("x-forwarded-for", "").strip()
    ip_addr = forwarded.split(",")[0].strip() if forwarded else None
    if not ip_addr and request.client is not None:
        ip_addr = request.client.host
    user_agent = request.headers.get("user-agent", "").strip() or None
    return (ip_addr[:64] if ip_addr else None, user_agent[:256] if user_agent else None)


async def get_session_user(request: Request) -> SessionUser | None:
    """
    Verify cookie signature/expiry and, when PostgreSQL is enabled, verify the session ID
    has not been revoked in `user_sessions`.
    """
    manager: SessionManager | None = getattr(request.app.state, "session_manager", None)
    if manager is None:
        return None
    user = manager.verify(request.cookies.get(manager.cookie_name))
    if user is None:
        return None

    db = getattr(request.app.state, "database", None)
    if db is not None and db.enabled:
        if not user.sid or not await db.is_session_active(user.sid):
            return None
    return user


async def resolve_user_id(
    request: Request,
    *,
    explicit_user_id: str | None = None,
    require_when_open: bool = False,
) -> str | None:
    """
    Resolve the effective `user_id` according to `settings.auth_mode`:
      - `github` (cloud mode): strictly require an active verified session and ignore `explicit_user_id`.
      - `none` (local mode): prefer active verified session if present, otherwise use `explicit_user_id`.
    """
    settings = request.app.state.settings
    session_user = await get_session_user(request)

    if settings.auth_mode == "github":
        if session_user is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required. Sign in with GitHub to continue.",
            )
        return session_user.user_id

    if session_user is not None:
        return session_user.user_id

    cleaned = explicit_user_id.strip() if isinstance(explicit_user_id, str) else ""
    if require_when_open and not cleaned:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Missing `user_id`.",
        )
    return cleaned or None
