"""GitHub OAuth 2.0 endpoints for per-user authentication and private repository access."""

from __future__ import annotations

from urllib.parse import urlencode, urlparse

import httpx
from fastapi import APIRouter, HTTPException, Query, Request, Response, status
from fastapi.responses import RedirectResponse
from pydantic import BaseModel

from app.core.logging import get_logger
from app.core.session import get_session_user, resolve_user_id
from app.infrastructure.token_store import GitHubTokenRecord

logger = get_logger("api.v1.auth")
session_router = APIRouter(prefix="/api/v1/auth", tags=["Session Auth"])
router = APIRouter(prefix="/api/v1/auth/github", tags=["GitHub OAuth"])
gitlab_router = APIRouter(prefix="/api/v1/auth/gitlab", tags=["GitLab OAuth"])

GITHUB_AUTHORIZE_URL = "https://github.com/login/oauth/authorize"
GITHUB_TOKEN_URL = "https://github.com/login/oauth/access_token"
GITHUB_USER_API_URL = "https://api.github.com/user"


def gitlab_token_key(user_id: str) -> str:
    """Namespace GitLab OAuth tokens inside TokenStore without breaking GitHub keys."""
    return f"gitlab:{user_id}"


class GitHubAuthStatusResponse(BaseModel):
    """Public GitHub OAuth connection status for a user (never exposes tokens)."""

    oauth_configured: bool
    connected: bool
    login: str | None = None
    avatar_url: str | None = None
    login_url: str


class DisconnectResponse(BaseModel):
    """Confirmation returned after disconnecting a user's GitHub OAuth token."""

    disconnected: bool
    user_id: str


class SessionUserResponse(BaseModel):
    """Public profile of the currently authenticated user."""

    user_id: str
    login: str
    avatar_url: str | None = None


class SessionStatusResponse(BaseModel):
    """Current authentication mode and verified session state."""

    auth_mode: str
    authenticated: bool
    oauth_configured: bool
    user: SessionUserResponse | None = None
    login_url: str = "/api/v1/auth/github/login"


@session_router.get("/session", response_model=SessionStatusResponse, summary="Inspect active session and auth mode")
async def auth_session(request: Request) -> SessionStatusResponse:
    """Return whether cloud GitHub login is enforced and the verified cookie user if signed in."""
    settings = request.app.state.settings
    session_user = get_session_user(request)
    return SessionStatusResponse(
        auth_mode=settings.auth_mode,
        authenticated=session_user is not None,
        oauth_configured=settings.github_oauth_configured,
        user=(
            SessionUserResponse(
                user_id=session_user.user_id,
                login=session_user.login,
                avatar_url=session_user.avatar_url,
            )
            if session_user is not None
            else None
        ),
    )


@session_router.post("/logout", summary="Sign out of the cloud session and revoke stored user tokens")
async def auth_logout(request: Request, response: Response) -> dict[str, bool]:
    """Clear the HttpOnly session cookie and delete stored OAuth tokens for the active user."""
    session_user = get_session_user(request)
    if session_user is not None:
        token_store = request.app.state.token_store
        await token_store.delete_token(session_user.user_id)
        await token_store.delete_token(gitlab_token_key(session_user.user_id))
        await request.app.state.database.record_audit(
            user_id=session_user.user_id,
            event_type="logout",
            status_code=200,
            detail=f"Signed out @{session_user.login}",
        )
        logger.info("Signed out user_id=%s (login=%s)", session_user.user_id, session_user.login)

    session_manager = getattr(request.app.state, "session_manager", None)
    if session_manager is not None:
        session_manager.clear_cookie(response)
    return {"logged_out": True}


def _safe_redirect_target(redirect_to: str | None, default_frontend_url: str) -> str:
    """Allow redirecting only back to the configured frontend origin to prevent open redirects."""
    fallback = default_frontend_url.rstrip("/")
    if not redirect_to:
        return fallback
    parsed_target = urlparse(redirect_to)
    parsed_default = urlparse(fallback)
    if (
        parsed_target.scheme in {"http", "https"}
        and parsed_target.netloc == parsed_default.netloc
    ):
        return redirect_to
    return fallback


@router.get("/status", response_model=GitHubAuthStatusResponse, summary="Check GitHub OAuth status")
async def github_auth_status(
    request: Request,
    user_id: str | None = Query(default=None, min_length=1, max_length=128),
) -> GitHubAuthStatusResponse:
    """Return whether the effective user has an active GitHub OAuth token stored."""
    settings = request.app.state.settings
    token_store = request.app.state.token_store
    effective_user = resolve_user_id(request, explicit_user_id=user_id, require_when_open=True)
    record = await token_store.get_token(effective_user)

    login_url = (
        "/api/v1/auth/github/login"
        if settings.auth_mode == "github"
        else f"/api/v1/auth/github/login?{urlencode({'user_id': effective_user})}"
    )
    return GitHubAuthStatusResponse(
        oauth_configured=settings.github_oauth_configured,
        connected=record is not None,
        login=record.login if record else None,
        avatar_url=record.avatar_url if record else None,
        login_url=login_url,
    )


@router.get("/login", summary="Initiate GitHub OAuth 2.0 login flow")
async def github_login(
    request: Request,
    user_id: str | None = Query(default=None, min_length=1, max_length=128),
    redirect_to: str | None = Query(default=None),
) -> RedirectResponse:
    """Generate a one-time CSRF state and redirect the user's browser to GitHub OAuth."""
    settings = request.app.state.settings
    if not settings.github_oauth_configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "GitHub OAuth is not configured on the server. Set GITHUB_OAUTH_CLIENT_ID "
                "and GITHUB_OAUTH_CLIENT_SECRET in agent_orchestrator/.env."
            ),
        )

    if settings.auth_mode == "github":
        effective_user = (user_id or "pending-github-login").strip()
    else:
        effective_user = resolve_user_id(request, explicit_user_id=user_id, require_when_open=True)

    token_store = request.app.state.token_store
    safe_redirect = _safe_redirect_target(redirect_to, settings.frontend_url)
    state = await token_store.create_oauth_state(user_id=effective_user, redirect_to=safe_redirect)

    params = urlencode(
        {
            "client_id": settings.github_oauth_client_id.strip(),
            "redirect_uri": settings.github_oauth_callback_url.strip(),
            "scope": settings.github_oauth_scopes.strip(),
            "state": state,
        }
    )
    logger.info("Redirecting user_id=%s to GitHub OAuth", effective_user)
    return RedirectResponse(url=f"{GITHUB_AUTHORIZE_URL}?{params}", status_code=status.HTTP_302_FOUND)


@router.get("/callback", summary="Handle GitHub OAuth callback and persist user token")
async def github_callback(
    request: Request,
    code: str | None = Query(default=None),
    state: str | None = Query(default=None),
    error: str | None = Query(default=None),
) -> RedirectResponse:
    """Validate CSRF state, exchange authorization code for an access token, and redirect back."""
    settings = request.app.state.settings
    token_store = request.app.state.token_store
    default_frontend = settings.frontend_url.rstrip("/")

    if error:
        logger.warning("GitHub OAuth denied or failed: %s", error)
        return RedirectResponse(
            url=f"{default_frontend}/?{urlencode({'github_auth': 'error', 'reason': error})}",
            status_code=status.HTTP_302_FOUND,
        )

    if not code or not state:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Missing required OAuth query parameters `code` or `state`.",
        )

    state_record = await token_store.consume_oauth_state(state)
    if state_record is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or expired OAuth state. Please try connecting GitHub again.",
        )

    async with httpx.AsyncClient(timeout=20.0) as client:
        token_resp = await client.post(
            GITHUB_TOKEN_URL,
            headers={"Accept": "application/json"},
            data={
                "client_id": settings.github_oauth_client_id.strip(),
                "client_secret": settings.github_oauth_client_secret.strip(),
                "code": code,
                "redirect_uri": settings.github_oauth_callback_url.strip(),
            },
        )
        token_data = token_resp.json()

        access_token = token_data.get("access_token")
        if not access_token:
            oauth_err = token_data.get("error_description") or token_data.get("error") or "token_exchange_failed"
            logger.error("GitHub OAuth token exchange failed: %s", oauth_err)
            return RedirectResponse(
                url=f"{state_record.redirect_to}/?{urlencode({'github_auth': 'error', 'reason': oauth_err})}",
                status_code=status.HTTP_302_FOUND,
            )

        # Fetch authenticated GitHub profile for display in the frontend and canonical cloud identity
        login = "github-user"
        avatar_url: str | None = None
        github_id: int | str | None = None
        user_resp = await client.get(
            GITHUB_USER_API_URL,
            headers={
                "Authorization": f"Bearer {access_token}",
                "Accept": "application/vnd.github+json",
            },
        )
        if user_resp.status_code == 200:
            profile = user_resp.json()
            login = str(profile.get("login") or login)
            avatar_url = profile.get("avatar_url")
            github_id = profile.get("id")
        elif settings.auth_mode == "github":
            logger.error("Failed to fetch GitHub user profile during login (status=%s)", user_resp.status_code)
            return RedirectResponse(
                url=f"{state_record.redirect_to}/?{urlencode({'github_auth': 'error', 'reason': 'profile_fetch_failed'})}",
                status_code=status.HTTP_302_FOUND,
            )

    effective_user_id = state_record.user_id
    if settings.auth_mode == "github":
        effective_user_id = f"github:{github_id}" if github_id is not None else f"github:{login}"

    await token_store.save_token(
        effective_user_id,
        GitHubTokenRecord(
            access_token=access_token,
            login=login,
            avatar_url=avatar_url,
            scopes=str(token_data.get("scope") or settings.github_oauth_scopes),
        ),
    )
    logger.info("GitHub OAuth connected for user_id=%s (login=%s)", effective_user_id, login)

    base_redirect = state_record.redirect_to.rstrip("/")
    query = urlencode({"github_auth": "connected", "github_user": login})
    redirect_resp = RedirectResponse(url=f"{base_redirect}/?{query}", status_code=status.HTTP_302_FOUND)
    if settings.auth_mode == "github":
        db = request.app.state.database
        await db.upsert_user(user_id=effective_user_id, login=login, avatar_url=avatar_url)
        await db.record_audit(
            user_id=effective_user_id,
            event_type="login",
            status_code=302,
            detail=f"GitHub login @{login}",
        )
        session_manager = request.app.state.session_manager
        session_user = session_manager.issue_user(
            user_id=effective_user_id,
            login=login,
            avatar_url=avatar_url,
        )
        session_manager.set_cookie(redirect_resp, session_user)
    return redirect_resp


@router.post("/disconnect", response_model=DisconnectResponse, summary="Disconnect GitHub OAuth token")
async def github_disconnect(
    request: Request,
    response: Response,
    user_id: str | None = Query(default=None, min_length=1, max_length=128),
) -> DisconnectResponse:
    """Delete the effective user's stored GitHub OAuth token (and clear cloud session if enforced)."""
    settings = request.app.state.settings
    token_store = request.app.state.token_store
    effective_user = resolve_user_id(request, explicit_user_id=user_id, require_when_open=True)
    await token_store.delete_token(effective_user)
    if settings.auth_mode == "github":
        await token_store.delete_token(gitlab_token_key(effective_user))
        request.app.state.session_manager.clear_cookie(response)
    logger.info("Disconnected GitHub OAuth token for user_id=%s", effective_user)
    return DisconnectResponse(disconnected=True, user_id=effective_user)


# ── GitLab OAuth 2.0 Endpoints ───────────────────────────────────────────────


@gitlab_router.get(
    "/status",
    response_model=GitHubAuthStatusResponse,
    summary="Check GitLab OAuth status",
)
async def gitlab_auth_status(
    request: Request,
    user_id: str | None = Query(default=None, min_length=1, max_length=128),
) -> GitHubAuthStatusResponse:
    """Return whether the effective user has an active GitLab OAuth token stored."""
    settings = request.app.state.settings
    token_store = request.app.state.token_store
    effective_user = resolve_user_id(request, explicit_user_id=user_id, require_when_open=True)
    record = await token_store.get_token(gitlab_token_key(effective_user))

    login_url = (
        "/api/v1/auth/gitlab/login"
        if settings.auth_mode == "github"
        else f"/api/v1/auth/gitlab/login?{urlencode({'user_id': effective_user})}"
    )
    return GitHubAuthStatusResponse(
        oauth_configured=settings.gitlab_oauth_configured,
        connected=record is not None,
        login=record.login if record else None,
        avatar_url=record.avatar_url if record else None,
        login_url=login_url,
    )


@gitlab_router.get("/login", summary="Initiate GitLab OAuth 2.0 login flow")
async def gitlab_login(
    request: Request,
    user_id: str | None = Query(default=None, min_length=1, max_length=128),
    redirect_to: str | None = Query(default=None),
) -> RedirectResponse:
    """Generate a one-time CSRF state and redirect the user's browser to GitLab OAuth."""
    settings = request.app.state.settings
    if not settings.gitlab_oauth_configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "GitLab OAuth is not configured on the server. Set GITLAB_OAUTH_CLIENT_ID "
                "and GITLAB_OAUTH_CLIENT_SECRET in agent_orchestrator/.env."
            ),
        )

    effective_user = resolve_user_id(request, explicit_user_id=user_id, require_when_open=True)
    token_store = request.app.state.token_store
    safe_redirect = _safe_redirect_target(redirect_to, settings.frontend_url)
    state = await token_store.create_oauth_state(user_id=effective_user, redirect_to=safe_redirect)

    gitlab_base = settings.gitlab_base_url.rstrip("/")
    params = urlencode(
        {
            "client_id": settings.gitlab_oauth_client_id.strip(),
            "redirect_uri": settings.gitlab_oauth_callback_url.strip(),
            "response_type": "code",
            "scope": settings.gitlab_oauth_scopes.strip(),
            "state": state,
        }
    )
    logger.info("Redirecting user_id=%s to GitLab OAuth", effective_user)
    return RedirectResponse(url=f"{gitlab_base}/oauth/authorize?{params}", status_code=status.HTTP_302_FOUND)


@gitlab_router.get("/callback", summary="Handle GitLab OAuth callback and persist user token")
async def gitlab_callback(
    request: Request,
    code: str | None = Query(default=None),
    state: str | None = Query(default=None),
    error: str | None = Query(default=None),
) -> RedirectResponse:
    """Validate CSRF state, exchange GitLab code for access token, and redirect back."""
    settings = request.app.state.settings
    token_store = request.app.state.token_store
    default_frontend = settings.frontend_url.rstrip("/")
    gitlab_base = settings.gitlab_base_url.rstrip("/")

    if error:
        logger.warning("GitLab OAuth denied or failed: %s", error)
        return RedirectResponse(
            url=f"{default_frontend}/?{urlencode({'gitlab_auth': 'error', 'reason': error})}",
            status_code=status.HTTP_302_FOUND,
        )

    if not code or not state:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Missing required OAuth query parameters `code` or `state`.",
        )

    state_record = await token_store.consume_oauth_state(state)
    if state_record is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or expired OAuth state. Please try connecting GitLab again.",
        )

    async with httpx.AsyncClient(timeout=20.0) as client:
        token_resp = await client.post(
            f"{gitlab_base}/oauth/token",
            headers={"Accept": "application/json"},
            data={
                "client_id": settings.gitlab_oauth_client_id.strip(),
                "client_secret": settings.gitlab_oauth_client_secret.strip(),
                "code": code,
                "grant_type": "authorization_code",
                "redirect_uri": settings.gitlab_oauth_callback_url.strip(),
            },
        )
        token_data = token_resp.json()
        access_token = token_data.get("access_token")
        if not access_token:
            oauth_err = token_data.get("error_description") or token_data.get("error") or "token_exchange_failed"
            logger.error("GitLab OAuth token exchange failed: %s", oauth_err)
            return RedirectResponse(
                url=f"{state_record.redirect_to}/?{urlencode({'gitlab_auth': 'error', 'reason': oauth_err})}",
                status_code=status.HTTP_302_FOUND,
            )

        login = "gitlab-user"
        avatar_url: str | None = None
        user_resp = await client.get(
            f"{gitlab_base}/api/v4/user",
            headers={"Authorization": f"Bearer {access_token}"},
        )
        if user_resp.status_code == 200:
            profile = user_resp.json()
            login = str(profile.get("username") or login)
            avatar_url = profile.get("avatar_url")

    await token_store.save_token(
        gitlab_token_key(state_record.user_id),
        GitHubTokenRecord(
            access_token=access_token,
            login=login,
            avatar_url=avatar_url,
            scopes=str(token_data.get("scope") or settings.gitlab_oauth_scopes),
        ),
    )
    logger.info("GitLab OAuth connected for user_id=%s (login=%s)", state_record.user_id, login)

    base_redirect = state_record.redirect_to.rstrip("/")
    query = urlencode({"gitlab_auth": "connected", "gitlab_user": login})
    return RedirectResponse(url=f"{base_redirect}/?{query}", status_code=status.HTTP_302_FOUND)


@gitlab_router.post(
    "/disconnect",
    response_model=DisconnectResponse,
    summary="Disconnect GitLab OAuth token",
)
async def gitlab_disconnect(
    request: Request,
    user_id: str | None = Query(default=None, min_length=1, max_length=128),
) -> DisconnectResponse:
    """Delete the effective user's stored GitLab OAuth token."""
    token_store = request.app.state.token_store
    effective_user = resolve_user_id(request, explicit_user_id=user_id, require_when_open=True)
    await token_store.delete_token(gitlab_token_key(effective_user))
    logger.info("Disconnected GitLab OAuth token for user_id=%s", effective_user)
    return DisconnectResponse(disconnected=True, user_id=effective_user)
