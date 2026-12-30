"""Atomic multi-file commit + PR endpoint for verified tests, fixes, and docs."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, Field

from app.agents.artifacts import extract_github_url
from app.agents.devops.tools import is_allowed_devops_path
from app.agents.shared_tools import (
    GITLAB_CREATE_BRANCH,
    GITLAB_CREATE_MERGE_REQUEST,
    GITLAB_PUSH_FILES,
)
from app.agents.test_debugger.tools import (
    CREATE_BRANCH,
    CREATE_PULL_REQUEST,
    PUSH_FILES,
    TEST_DEBUG_ALLOWED_TOOLS,
    is_allowed_code_or_test_path,
)
from app.api.v1.endpoints.auth import gitlab_token_key
from app.core.logging import get_logger
from app.core.session import resolve_user_id
from app.security import OutputGuard, SecretScanner

logger = get_logger("api.v1.changes")
router = APIRouter(prefix="/api/v1/changes", tags=["Code & Test Commits"])


class CommitFileItem(BaseModel):
    """Single repository file to commit atomically."""

    path: str = Field(..., min_length=1, max_length=256)
    content: str = Field(..., min_length=1)


class CommitChangesRequest(BaseModel):
    """Payload submitted when committing one or more verified code/test files in one PR."""

    user_id: str | None = Field(default=None, min_length=1, max_length=128)
    provider: Literal["github", "gitlab"] = Field(default="github")
    owner: str = Field(..., min_length=1, max_length=200)
    repo: str = Field(..., min_length=1, max_length=100)
    files: list[CommitFileItem] = Field(..., min_length=1, max_length=25)
    branch: str = Field(default="test/add-tests-and-fixes", min_length=1, max_length=128)
    base_branch: str = Field(default="main", min_length=1, max_length=128)
    create_new_branch: bool = Field(
        default=True,
        description="Create `branch` from `base_branch` before committing.",
    )
    open_pr: bool = Field(
        default=True,
        description="Automatically open a Pull Request into `base_branch` when `branch != base_branch`.",
    )
    commit_message: str = Field(
        default="add verified tests and bug fixes",
        min_length=1,
        max_length=200,
    )
    allow_workflows: bool = Field(
        default=False,
        description=(
            "Explicit human confirmation flag required to commit `.github/workflows/*.yml` files."
        ),
    )
    pr_title: str | None = Field(default=None, max_length=200)
    pr_body: str | None = Field(default=None, max_length=4000)


class CommitChangesResponse(BaseModel):
    """Result of committing one or more files atomically via GitHub MCP."""

    committed: bool = True
    owner: str
    repo: str
    branch: str
    files_committed: list[str]
    commit_url: str | None = None
    pr_url: str | None = None
    message: str


@router.post(
    "/commit",
    response_model=CommitChangesResponse,
    status_code=status.HTTP_200_OK,
    summary="Commit one or more verified code/test files atomically and optionally open a PR",
)
async def commit_changes(body: CommitChangesRequest, request: Request) -> CommitChangesResponse:
    """
    Atomic multi-file commit workflow backed by GitHub MCP `push_files` and per-user OAuth:
      1. Validate every file path against protected paths (`.github/workflows/*`, `.env*`, keys, `..`).
      2. Require an active user GitHub OAuth token from `TokenStore`.
      3. Create the target branch from `base_branch` if requested.
      4. Push all files together in one atomic commit (`push_files`, `readonly=False`).
      5. Optionally open a Pull Request (`create_pull_request`, `readonly=False`).
    """
    for item in body.files:
        path = item.path.strip()
        allowed_code = is_allowed_code_or_test_path(path)
        allowed_workflow = body.allow_workflows and is_allowed_devops_path(path)
        if not (allowed_code or allowed_workflow):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    f"Refused protected or unsafe path '{item.path}'. "
                    "Workflow files require explicit confirmation (`allow_workflows=true`), "
                    "and `.env*`, keys, `.git/`, and traversal paths are always blocked."
                ),
            )

    token_store = request.app.state.token_store
    mcp_client = request.app.state.mcp_client
    allowed = set(TEST_DEBUG_ALLOWED_TOOLS)

    effective_user_id = await resolve_user_id(
        request, explicit_user_id=body.user_id, require_when_open=True
    )

    settings = getattr(request.app.state, "settings", None)
    output_guard = OutputGuard(
        enabled=settings.security_output_guard_enabled if settings else True,
        secret_scanner=SecretScanner(
            enabled=settings.security_secret_scanner_enabled if settings else True
        ),
    )
    for item in body.files:
        violation = output_guard.validate_commit_file(item.path.strip(), item.content)
        if violation:
            db = getattr(request.app.state, "database", None)
            if db is not None and db.enabled:
                await db.record_audit(
                    user_id=effective_user_id,
                    event_type="security_commit_blocked",
                    repo=f"{body.owner}/{body.repo}",
                    prompt_preview=violation[:200],
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                )
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=violation,
            )
    token_key = (
        gitlab_token_key(effective_user_id) if body.provider == "gitlab" else effective_user_id
    )
    record = await token_store.get_token(token_key)
    if record is None:
        provider_label = "GitLab" if body.provider == "gitlab" else "GitHub"
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"{provider_label} OAuth connection required to commit files. Click 'Connect {provider_label}' first.",
        )

    token = record.access_token
    target_branch = body.branch.strip()
    base_branch = body.base_branch.strip()
    project_path = f"{body.owner.strip('/')}/{body.repo.strip('/')}"

    if body.provider == "gitlab":
        if body.create_new_branch and target_branch != base_branch:
            try:
                await mcp_client.execute_tool(
                    GITLAB_CREATE_BRANCH,
                    {"project_path": project_path, "branch": target_branch, "ref": base_branch},
                    allowed_tools=allowed,
                    agent_name="test_debug_agent",
                    auth_token=token,
                    readonly=False,
                )
            except Exception as exc:
                logger.warning("GitLab branch creation note for %s: %s", target_branch, exc)

        push_raw = await mcp_client.execute_tool(
            GITLAB_PUSH_FILES,
            {
                "project_path": project_path,
                "branch": target_branch,
                "commit_message": body.commit_message,
                "files": [{"path": f.path.strip(), "content": f.content} for f in body.files],
            },
            allowed_tools=allowed,
            agent_name="test_debug_agent",
            auth_token=token,
            readonly=False,
        )
        if '"status": "error"' in push_raw:
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=push_raw)

        commit_url = extract_github_url(push_raw)
        committed_paths = [f.path.strip() for f in body.files]
        pr_url: str | None = None
        if body.open_pr and target_branch != base_branch:
            files_bullet = "\n".join(f"- `{p}`" for p in committed_paths)
            pr_body = body.pr_body or f"Verified changes submitted via SLM DevOps Assistant:\n\n{files_bullet}"
            try:
                mr_raw = await mcp_client.execute_tool(
                    GITLAB_CREATE_MERGE_REQUEST,
                    {
                        "project_path": project_path,
                        "source_branch": target_branch,
                        "target_branch": base_branch,
                        "title": body.pr_title or body.commit_message,
                        "description": pr_body,
                    },
                    allowed_tools=allowed,
                    agent_name="test_debug_agent",
                    auth_token=token,
                    readonly=False,
                )
                if '"status": "error"' not in mr_raw:
                    pr_url = extract_github_url(mr_raw)
            except Exception as exc:
                logger.warning("GitLab MR creation skipped/failed: %s", exc)

        await request.app.state.database.record_audit(
            user_id=effective_user_id,
            event_type="code_commit",
            selected_agent="test_debug_agent",
            status_code=200,
            detail=f"gitlab:{body.owner}/{body.repo}:{len(committed_paths)} file(s)@{target_branch}",
        )

        file_summary = f"`{committed_paths[0]}`" if len(committed_paths) == 1 else f"{len(committed_paths)} files"
        return CommitChangesResponse(
            committed=True,
            owner=body.owner,
            repo=body.repo,
            branch=target_branch,
            files_committed=committed_paths,
            commit_url=commit_url,
            pr_url=pr_url,
            message=(
                f"Committed {file_summary} to `{target_branch}` and opened a Merge Request."
                if pr_url
                else f"Committed {file_summary} to `{target_branch}`."
            ),
        )

    # 1. Create new branch from base_branch if requested
    if body.create_new_branch and target_branch != base_branch:
        try:
            await mcp_client.execute_tool(
                CREATE_BRANCH,
                {
                    "owner": body.owner,
                    "repo": body.repo,
                    "branch": target_branch,
                    "from_branch": base_branch,
                },
                allowed_tools=allowed,
                agent_name="test_debug_agent",
                auth_token=token,
                readonly=False,
            )
        except Exception as exc:
            if "already exists" not in str(exc).lower() and "422" not in str(exc):
                logger.warning("Branch creation note for %s: %s", target_branch, exc)

    # 2. Push all files together in one atomic commit
    push_raw = await mcp_client.execute_tool(
        PUSH_FILES,
        {
            "owner": body.owner,
            "repo": body.repo,
            "branch": target_branch,
            "message": body.commit_message,
            "files": [{"path": f.path.strip(), "content": f.content} for f in body.files],
        },
        allowed_tools=allowed,
        agent_name="test_debug_agent",
        auth_token=token,
        readonly=False,
    )
    if push_raw.startswith("MCP Tool Error:"):
        lower_err = push_raw.lower()
        if "workflow" in lower_err and ("scope" in lower_err or "oauth" in lower_err):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    "GitHub rejected `.github/workflows/*` push because your OAuth token is "
                    "missing the `workflow` scope. Click Disconnect → Connect GitHub in the "
                    "sidebar to re-authorize with `workflow` scope and retry."
                ),
            )
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=push_raw)

    commit_url = extract_github_url(push_raw)
    committed_paths = [f.path.strip() for f in body.files]

    # 3. Optionally open a Pull Request
    pr_url: str | None = None
    if body.open_pr and target_branch != base_branch:
        files_bullet = "\n".join(f"- `{p}`" for p in committed_paths)
        pr_body = (
            body.pr_body
            or f"Verified changes submitted via Test & Debug Agent:\n\n{files_bullet}"
        )
        try:
            pr_raw = await mcp_client.execute_tool(
                CREATE_PULL_REQUEST,
                {
                    "owner": body.owner,
                    "repo": body.repo,
                    "title": body.pr_title or body.commit_message,
                    "head": target_branch,
                    "base": base_branch,
                    "body": pr_body,
                },
                allowed_tools=allowed,
                agent_name="test_debug_agent",
                auth_token=token,
                readonly=False,
            )
            if not pr_raw.startswith("MCP Tool Error:"):
                pr_url = extract_github_url(pr_raw)
        except Exception as exc:
            logger.warning("PR creation skipped/failed after atomic commit: %s", exc)

    logger.info(
        "Committed %d file(s) to %s/%s on branch %s (pr=%s)",
        len(committed_paths),
        body.owner,
        body.repo,
        target_branch,
        bool(pr_url),
    )

    await request.app.state.database.record_audit(
        user_id=effective_user_id,
        event_type="code_commit",
        selected_agent="test_debug_agent",
        status_code=200,
        detail=f"github:{body.owner}/{body.repo}:{len(committed_paths)} file(s)@{target_branch}",
    )

    file_summary = (
        f"`{committed_paths[0]}`"
        if len(committed_paths) == 1
        else f"{len(committed_paths)} files"
    )
    return CommitChangesResponse(
        committed=True,
        owner=body.owner,
        repo=body.repo,
        branch=target_branch,
        files_committed=committed_paths,
        commit_url=commit_url,
        pr_url=pr_url,
        message=(
            f"Committed {file_summary} to `{target_branch}` and opened a Pull Request."
            if pr_url
            else f"Committed {file_summary} to `{target_branch}`."
        ),
    )
