"""GitHub App installation flow endpoints for short-lived, repo-scoped scan tokens."""

from __future__ import annotations

from urllib.parse import urlencode

from fastapi import APIRouter, HTTPException, Query, Request, status
from fastapi.responses import RedirectResponse

from app.core.session import resolve_user_id

router = APIRouter(prefix="/api/v1/github-app", tags=["GitHub App"])


@router.get("/status", summary="Inspect GitHub App configuration and user installations")
async def github_app_status(
    request: Request,
    user_id: str | None = Query(default=None, min_length=1, max_length=128),
) -> dict[str, object]:
    """Return whether GitHub App credentials are configured and list user installations."""
    effective_user = await resolve_user_id(request, explicit_user_id=user_id, require_when_open=False)
    gh_app = request.app.state.github_app
    db = request.app.state.database
    installations = (
        await db.scans.list_installations(effective_user)
        if db.enabled and effective_user
        else []
    )
    return {
        "configured": gh_app.configured,
        "installations": installations,
    }


@router.get("/install-url", summary="Generate CSRF-protected GitHub App installation URL")
async def github_app_install_url(
    request: Request,
    user_id: str | None = Query(default=None, min_length=1, max_length=128),
    redirect_to: str = Query(default="/"),
) -> dict[str, str]:
    """Create a short-lived anti-CSRF state and return the GitHub App installation URL."""
    gh_app = request.app.state.github_app
    if not gh_app.configured:
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="GitHub App is not configured (set GITHUB_APP_ID, GITHUB_APP_SLUG, GITHUB_APP_PRIVATE_KEY).",
        )
    effective_user = await resolve_user_id(request, explicit_user_id=user_id, require_when_open=True)
    assert effective_user is not None
    state = await request.app.state.token_store.create_oauth_state(effective_user, redirect_to)
    try:
        install_url = gh_app.build_install_url(state=state)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_501_NOT_IMPLEMENTED, detail=str(exc)) from exc
    return {"install_url": install_url}


@router.get("/callback", summary="GitHub App post-installation callback")
async def github_app_callback(
    request: Request,
    installation_id: int = Query(..., ge=1),
    state: str = Query(..., min_length=8),
    setup_action: str = Query(default="install"),
) -> RedirectResponse:
    """Validate CSRF state, fetch installation metadata from GitHub, and persist it for the user."""
    settings = request.app.state.settings
    gh_app = request.app.state.github_app
    db = request.app.state.database
    if not gh_app.configured:
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="GitHub App is not configured.",
        )

    state_record = await request.app.state.token_store.consume_oauth_state(state)
    if state_record is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or expired GitHub App installation state.",
        )

    info = await gh_app.get_installation(installation_id)
    account = info.get("account") or {}
    account_login = str(account.get("login") or "unknown")
    account_type = str(account.get("type") or "User")

    if db.enabled:
        await db.scans.upsert_installation(
            user_id=state_record.user_id,
            installation_id=installation_id,
            account_login=account_login,
            account_type=account_type,
        )
        await db.record_audit(
            user_id=state_record.user_id,
            event_type="github_app_install",
            detail=f"installation_id={installation_id} account={account_login} action={setup_action}",
        )

    params = urlencode({"github_app_installed": "1", "installation_id": installation_id})
    target = state_record.redirect_to if state_record.redirect_to.startswith("/") else "/"
    base = settings.frontend_url.rstrip("/")
    return RedirectResponse(url=f"{base}{target}?{params}", status_code=status.HTTP_302_FOUND)


@router.get("/installations", summary="List user's connected GitHub App installations")
async def list_installations(
    request: Request,
    user_id: str | None = Query(default=None, min_length=1, max_length=128),
) -> dict[str, object]:
    effective_user = await resolve_user_id(request, explicit_user_id=user_id, require_when_open=True)
    db = request.app.state.database
    if not db.enabled:
        return {"enabled": False, "installations": []}
    assert effective_user is not None
    return {"enabled": True, "installations": await db.scans.list_installations(effective_user)}


@router.get(
    "/installations/{installation_id}/repos",
    summary="List repositories accessible to a connected GitHub App installation",
)
async def list_installation_repositories(
    installation_id: int,
    request: Request,
    user_id: str | None = Query(default=None, min_length=1, max_length=128),
) -> dict[str, object]:
    effective_user = await resolve_user_id(request, explicit_user_id=user_id, require_when_open=True)
    db = request.app.state.database
    gh_app = request.app.state.github_app
    if not db.enabled or not gh_app.configured:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Database and GitHub App configuration are required.",
        )
    assert effective_user is not None
    installation = await db.scans.get_installation(effective_user, installation_id)
    if installation is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Installation not found.")

    repos = await gh_app.list_installation_repos(installation_id)
    return {
        "installation_id": installation_id,
        "repositories": [
            {
                "full_name": r.get("full_name"),
                "html_url": r.get("html_url"),
                "default_branch": r.get("default_branch"),
                "private": bool(r.get("private")),
            }
            for r in repos
        ],
    }

