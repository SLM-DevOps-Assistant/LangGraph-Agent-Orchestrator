"""GitHub OAuth 2.0 endpoints for per-user authentication and private repository access."""

from __future__ import annotations

from urllib.parse import urlencode, urlparse

import httpx
from fastapi import APIRouter, HTTPException, Query, Request, status
from fastapi.responses import RedirectResponse
from pydantic import BaseModel

from app.core.logging import get_logger
from app.infrastructure.token_store import GitHubTokenRecord

logger = get_logger("api.v1.auth")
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
    user_id: str = Query(..., min_length=1, max_length=128),
) -> GitHubAuthStatusResponse:
    """Return whether `user_id` has an active GitHub OAuth token stored."""
    settings = request.app.state.settings
    token_store = request.app.state.token_store
    record = await token_store.get_token(user_id)

    login_url = f"/api/v1/auth/github/login?{urlencode({'user_id': user_id})}"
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
    user_id: str = Query(..., min_length=1, max_length=128),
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

    token_store = request.app.state.token_store
    safe_redirect = _safe_redirect_target(redirect_to, settings.frontend_url)
    state = await token_store.create_oauth_state(user_id=user_id, redirect_to=safe_redirect)

    params = urlencode(
        {
            "client_id": settings.github_oauth_client_id.strip(),
            "redirect_uri": settings.github_oauth_callback_url.strip(),
            "scope": settings.github_oauth_scopes.strip(),
            "state": state,
        }
    )
    logger.info("Redirecting user_id=%s to GitHub OAuth", user_id)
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

        # Fetch authenticated GitHub profile for display in the frontend
        login = "github-user"
        avatar_url: str | None = None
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

    await token_store.save_token(
        state_record.user_id,
        GitHubTokenRecord(
            access_token=access_token,
            login=login,
            avatar_url=avatar_url,
            scopes=str(token_data.get("scope") or settings.github_oauth_scopes),
        ),
    )
    logger.info("GitHub OAuth connected for user_id=%s (login=%s)", state_record.user_id, login)

    base_redirect = state_record.redirect_to.rstrip("/")
    query = urlencode({"github_auth": "connected", "github_user": login})
    return RedirectResponse(url=f"{base_redirect}/?{query}", status_code=status.HTTP_302_FOUND)


@router.post("/disconnect", response_model=DisconnectResponse, summary="Disconnect GitHub OAuth token")
async def github_disconnect(
    request: Request,
    user_id: str = Query(..., min_length=1, max_length=128),
) -> DisconnectResponse:
    """Delete the user's stored GitHub OAuth token."""
    token_store = request.app.state.token_store
    await token_store.delete_token(user_id)
    logger.info("Disconnected GitHub OAuth token for user_id=%s", user_id)
    return DisconnectResponse(disconnected=True, user_id=user_id)


# ── GitLab OAuth 2.0 Endpoints ───────────────────────────────────────────────


@gitlab_router.get(
    "/status",
    response_model=GitHubAuthStatusResponse,
    summary="Check GitLab OAuth status",
)
async def gitlab_auth_status(
    request: Request,
    user_id: str = Query(..., min_length=1, max_length=128),
) -> GitHubAuthStatusResponse:
    """Return whether `user_id` has an active GitLab OAuth token stored."""
    settings = request.app.state.settings
    token_store = request.app.state.token_store
    record = await token_store.get_token(gitlab_token_key(user_id))

    login_url = f"/api/v1/auth/gitlab/login?{urlencode({'user_id': user_id})}"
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
    user_id: str = Query(..., min_length=1, max_length=128),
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

    token_store = request.app.state.token_store
    safe_redirect = _safe_redirect_target(redirect_to, settings.frontend_url)
    state = await token_store.create_oauth_state(user_id=user_id, redirect_to=safe_redirect)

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
    logger.info("Redirecting user_id=%s to GitLab OAuth", user_id)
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
    user_id: str = Query(..., min_length=1, max_length=128),
) -> DisconnectResponse:
    """Delete the user's stored GitLab OAuth token."""
    token_store = request.app.state.token_store
    await token_store.delete_token(gitlab_token_key(user_id))
    logger.info("Disconnected GitLab OAuth token for user_id=%s", user_id)
    return DisconnectResponse(disconnected=True, user_id=user_id)
