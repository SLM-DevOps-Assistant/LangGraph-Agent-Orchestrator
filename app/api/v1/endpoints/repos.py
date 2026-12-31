"""Backend REST API for automated Trivy repository scanning, reports, and solutions."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request, status
from pydantic import BaseModel, Field, field_validator

from app.core.session import resolve_user_id
from app.services.scan_orchestrator import parse_github_repo_url

router = APIRouter(prefix="/api/v1", tags=["Security Scanning"])


class CreateMonitoredRepoRequest(BaseModel):
    """Request payload to enroll a GitHub repository in automated security scanning."""

    repo_url: str = Field(..., min_length=15, max_length=512)
    branch: str = Field(default="main", min_length=1, max_length=128)
    enabled: bool = Field(default=True)
    scan_interval_minutes: int = Field(default=360, ge=360, le=10080)
    installation_id: int | None = Field(default=None, ge=1)
    scanners: list[Literal["vuln", "misconfig", "secret"]] = Field(
        default_factory=lambda: ["vuln", "misconfig", "secret"],
        min_length=1,
    )
    scan_immediately: bool = Field(
        default=True,
        description="Enqueue an initial scan immediately after registering the repository.",
    )

    @field_validator("repo_url")
    @classmethod
    def validate_repo_url(cls, value: str) -> str:
        normalized, _, _ = parse_github_repo_url(value)
        return normalized

    @field_validator("branch")
    @classmethod
    def validate_branch(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or cleaned.startswith("-") or any(
            ch in cleaned for ch in (" ", ";", "&", "|", "`", "$")
        ):
            raise ValueError("Invalid git branch name.")
        return cleaned


class UpdateMonitoredRepoRequest(BaseModel):
    """Partial update payload to toggle auto-scanning or adjust schedule/branch."""

    enabled: bool | None = None
    branch: str | None = Field(default=None, min_length=1, max_length=128)
    scan_interval_minutes: int | None = Field(default=None, ge=360, le=10080)
    installation_id: int | None = Field(default=None, ge=1)
    scanners: list[Literal["vuln", "misconfig", "secret"]] | None = Field(
        default=None, min_length=1
    )

    @field_validator("branch")
    @classmethod
    def validate_branch(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned or cleaned.startswith("-") or any(
            ch in cleaned for ch in (" ", ";", "&", "|", "`", "$")
        ):
            raise ValueError("Invalid git branch name.")
        return cleaned


def _require_db(request: Request):
    db = request.app.state.database
    if not db.enabled:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="PostgreSQL database is required for automated repository scanning.",
        )
    return db


@router.post("/repos", status_code=status.HTTP_201_CREATED, summary="Register a repository for automated Trivy scanning")
async def add_monitored_repo(
    body: CreateMonitoredRepoRequest,
    request: Request,
    user_id: str | None = Query(default=None, min_length=1, max_length=128),
) -> dict[str, object]:
    """Enroll a GitHub repository with a minimum 6-hour schedule and optional GitHub App installation."""
    effective_user = await resolve_user_id(request, explicit_user_id=user_id, require_when_open=True)
    assert effective_user is not None
    db = _require_db(request)
    settings = request.app.state.settings

    if body.scan_interval_minutes < settings.scanner_min_interval_minutes:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Minimum scan interval is {settings.scanner_min_interval_minutes} minutes (6 hours).",
        )

    existing_count = await db.scans.count_user_repos(effective_user)
    if existing_count >= settings.scanner_max_repos_per_user:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Repository limit reached ({settings.scanner_max_repos_per_user} max per user).",
        )

    if body.installation_id is not None:
        inst = await db.scans.get_installation(effective_user, body.installation_id)
        if inst is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Specified GitHub App installation_id is not linked to your account.",
            )

    try:
        repo = await db.scans.create_monitored_repo(
            user_id=effective_user,
            repo_url=body.repo_url,
            branch=body.branch,
            installation_id=body.installation_id,
            enabled=body.enabled,
            scan_interval_minutes=body.scan_interval_minutes,
            scanners=list(body.scanners),
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    queued_scan = None
    if body.scan_immediately and body.enabled:
        queued_scan = await db.scans.enqueue_scan_run(
            repo_id=str(repo["id"]),
            user_id=effective_user,
            trigger_type="manual",
        )

    return {"repository": repo, "queued_scan": queued_scan}


@router.get("/repos", summary="List monitored repositories and latest scan summary")
async def list_monitored_repos(
    request: Request,
    user_id: str | None = Query(default=None, min_length=1, max_length=128),
) -> dict[str, object]:
    effective_user = await resolve_user_id(request, explicit_user_id=user_id, require_when_open=True)
    assert effective_user is not None
    db = request.app.state.database
    if not db.enabled:
        return {"enabled": False, "repositories": []}
    repos = await db.scans.list_monitored_repos(effective_user)
    return {"enabled": True, "repositories": repos}


@router.get("/repos/{repo_id}", summary="Get monitored repository details")
async def get_monitored_repo(
    repo_id: str,
    request: Request,
    user_id: str | None = Query(default=None, min_length=1, max_length=128),
) -> dict[str, object]:
    effective_user = await resolve_user_id(request, explicit_user_id=user_id, require_when_open=True)
    assert effective_user is not None
    db = _require_db(request)
    repo = await db.scans.get_monitored_repo(effective_user, repo_id)
    if repo is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Repository not found.")
    return {"repository": repo}


@router.patch("/repos/{repo_id}", summary="Enable/disable auto-scanning or update schedule")
async def update_monitored_repo(
    repo_id: str,
    body: UpdateMonitoredRepoRequest,
    request: Request,
    user_id: str | None = Query(default=None, min_length=1, max_length=128),
) -> dict[str, object]:
    effective_user = await resolve_user_id(request, explicit_user_id=user_id, require_when_open=True)
    assert effective_user is not None
    db = _require_db(request)
    settings = request.app.state.settings

    if (
        body.scan_interval_minutes is not None
        and body.scan_interval_minutes < settings.scanner_min_interval_minutes
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Minimum scan interval is {settings.scanner_min_interval_minutes} minutes (6 hours).",
        )

    if body.installation_id is not None:
        inst = await db.scans.get_installation(effective_user, body.installation_id)
        if inst is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Specified GitHub App installation_id is not linked to your account.",
            )

    updated = await db.scans.update_monitored_repo(
        effective_user,
        repo_id,
        enabled=body.enabled,
        branch=body.branch,
        scan_interval_minutes=body.scan_interval_minutes,
        installation_id=body.installation_id,
        scanners=list(body.scanners) if body.scanners is not None else None,
    )
    if updated is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Repository not found.")
    return {"repository": updated}


@router.delete("/repos/{repo_id}", summary="Remove a repository from automated scanning")
async def delete_monitored_repo(
    repo_id: str,
    request: Request,
    user_id: str | None = Query(default=None, min_length=1, max_length=128),
) -> dict[str, object]:
    effective_user = await resolve_user_id(request, explicit_user_id=user_id, require_when_open=True)
    assert effective_user is not None
    db = _require_db(request)
    deleted = await db.scans.delete_monitored_repo(effective_user, repo_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Repository not found.")
    return {"deleted": True, "repo_id": repo_id}


@router.post(
    "/repos/{repo_id}/scan",
    status_code=status.HTTP_202_ACCEPTED,
    summary="Trigger an immediate Trivy security scan",
)
async def trigger_repo_scan(
    repo_id: str,
    request: Request,
    mode: Literal["queue", "inline"] = Query(default="queue"),
    user_id: str | None = Query(default=None, min_length=1, max_length=128),
) -> dict[str, object]:
    """Queue a scan for the background worker (`mode=queue`) or run immediately (`mode=inline`)."""
    effective_user = await resolve_user_id(request, explicit_user_id=user_id, require_when_open=True)
    assert effective_user is not None
    db = _require_db(request)
    repo = await db.scans.get_monitored_repo(effective_user, repo_id)
    if repo is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Repository not found.")

    scan = await db.scans.enqueue_scan_run(
        repo_id=repo_id,
        user_id=effective_user,
        trigger_type="manual",
    )

    if mode == "inline":
        claimed = await db.scans.claim_queued_scan_runs(limit=10)
        match = next((c for c in claimed if c["scan"]["id"] == scan["id"]), None)
        if match is not None:
            await request.app.state.scan_orchestrator.run_claimed_scan(match)
        completed = await db.scans.get_scan_run(effective_user, str(scan["id"]))
        return {"scan": completed}

    return {"scan": scan}


@router.get("/repos/{repo_id}/scans", summary="List security scan history for a repository")
async def list_repo_scans(
    repo_id: str,
    request: Request,
    limit: int = Query(default=20, ge=1, le=100),
    user_id: str | None = Query(default=None, min_length=1, max_length=128),
) -> dict[str, object]:
    effective_user = await resolve_user_id(request, explicit_user_id=user_id, require_when_open=True)
    assert effective_user is not None
    db = _require_db(request)
    repo = await db.scans.get_monitored_repo(effective_user, repo_id)
    if repo is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Repository not found.")
    scans = await db.scans.list_scan_runs(effective_user, repo_id, limit=limit)
    return {"repo_id": repo_id, "scans": scans}


@router.get("/scans/{scan_id}", summary="Get full scan findings, Markdown report, and proposed solutions")
async def get_scan_detail(
    scan_id: str,
    request: Request,
    user_id: str | None = Query(default=None, min_length=1, max_length=128),
) -> dict[str, object]:
    effective_user = await resolve_user_id(request, explicit_user_id=user_id, require_when_open=True)
    assert effective_user is not None
    db = _require_db(request)
    scan = await db.scans.get_scan_run(effective_user, scan_id)
    if scan is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Scan run not found.")
    return {"scan": scan}

