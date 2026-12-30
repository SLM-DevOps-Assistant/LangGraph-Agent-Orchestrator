"""Direct one-click documentation commit endpoint backed by GitHub MCP and user OAuth."""

from __future__ import annotations

import json
import re
from typing import Literal

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, Field

from app.agents.artifacts import extract_github_url
from app.agents.documentation.tools import (
    CREATE_BRANCH,
    CREATE_OR_UPDATE_FILE,
    CREATE_PULL_REQUEST,
    DOCUMENTATION_ALLOWED_TOOLS,
    is_allowed_doc_path,
)
from app.agents.shared_tools import (
    GET_FILE_CONTENTS,
    GITLAB_CREATE_BRANCH,
    GITLAB_CREATE_MERGE_REQUEST,
    GITLAB_CREATE_OR_UPDATE_FILE,
)
from app.api.v1.endpoints.auth import gitlab_token_key
from app.core.logging import get_logger
from app.core.session import resolve_user_id
from app.security import OutputGuard, SecretScanner

logger = get_logger("api.v1.docs")
router = APIRouter(prefix="/api/v1/docs", tags=["Documentation Commits"])

_SHA_PATTERN = re.compile(r"SHA:\s*([0-9a-f]{40})", re.IGNORECASE)
_URL_PATTERN = re.compile(r"https://github\.com/[^\s\"'<>)}\]]+")


class CommitDocRequest(BaseModel):
    """Payload submitted when the user clicks 'Commit to GitHub' on a README preview card."""

    user_id: str | None = Field(default=None, min_length=1, max_length=128)
    provider: Literal["github", "gitlab"] = Field(default="github")
    owner: str = Field(..., min_length=1, max_length=200)
    repo: str = Field(..., min_length=1, max_length=100)
    path: str = Field(default="README.md", min_length=1, max_length=256)
    content: str = Field(..., min_length=1)
    branch: str = Field(default="docs/update-readme", min_length=1, max_length=128)
    base_branch: str = Field(default="main", min_length=1, max_length=128)
    create_new_branch: bool = Field(
        default=True,
        description="Create `branch` from `base_branch` before committing (safe default).",
    )
    open_pr: bool = Field(
        default=True,
        description="Automatically open a Pull Request into `base_branch` when `branch != base_branch`.",
    )
    commit_message: str = Field(
        default="update README documentation",
        min_length=1,
        max_length=200,
    )


class CommitDocResponse(BaseModel):
    """Result of committing a documentation file via GitHub MCP."""

    committed: bool = True
    owner: str
    repo: str
    path: str
    branch: str
    commit_url: str | None = None
    pr_url: str | None = None
    message: str


def _extract_github_url(text: str) -> str | None:
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            for key in ("html_url", "url"):
                val = data.get(key)
                if isinstance(val, str) and val.startswith("https://github.com/"):
                    return val
            commit = data.get("commit")
            if isinstance(commit, dict) and isinstance(commit.get("html_url"), str):
                return commit["html_url"]
    except Exception:
        pass
    match = _URL_PATTERN.search(text)
    return match.group(0) if match else None


@router.post(
    "/commit",
    response_model=CommitDocResponse,
    status_code=status.HTTP_200_OK,
    summary="Commit a drafted Markdown documentation file to GitHub using the user's OAuth token",
)
async def commit_document(body: CommitDocRequest, request: Request) -> CommitDocResponse:
    """
    Deterministic, least-privilege documentation commit workflow:
      1. Enforce doc-only path allow-list (`README.md`, `*.md`, `docs/*`).
      2. Require an active user GitHub OAuth token from `TokenStore`.
      3. Optionally create the target branch from `base_branch`.
      4. Look up existing blob SHA (if updating an existing file).
      5. Commit via `github-mcp` (`create_or_update_file`).
      6. Optionally open a Pull Request (`create_pull_request`).
    """
    if not is_allowed_doc_path(body.path):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Only documentation files (*.md, docs/*) can be committed here. Refused: '{body.path}'.",
        )

    token_store = request.app.state.token_store
    mcp_client = request.app.state.mcp_client
    allowed = set(DOCUMENTATION_ALLOWED_TOOLS)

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
    violation = output_guard.validate_commit_file(body.path.strip(), body.content)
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

    if body.provider == "gitlab":
        project_path = f"{body.owner.strip('/')}/{body.repo.strip('/')}"
        if body.create_new_branch and target_branch != base_branch:
            try:
                await mcp_client.execute_tool(
                    GITLAB_CREATE_BRANCH,
                    {"project_path": project_path, "branch": target_branch, "ref": base_branch},
                    allowed_tools=allowed,
                    agent_name="documentation_agent",
                    auth_token=token,
                    readonly=False,
                )
            except Exception as exc:
                logger.warning("GitLab branch creation note for %s: %s", target_branch, exc)

        commit_raw = await mcp_client.execute_tool(
            GITLAB_CREATE_OR_UPDATE_FILE,
            {
                "project_path": project_path,
                "file_path": body.path,
                "content": body.content,
                "commit_message": body.commit_message,
                "branch": target_branch,
            },
            allowed_tools=allowed,
            agent_name="documentation_agent",
            auth_token=token,
            readonly=False,
        )
        if '"status": "error"' in commit_raw:
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=commit_raw)

        commit_url = extract_github_url(commit_raw)
        pr_url: str | None = None
        if body.open_pr and target_branch != base_branch:
            try:
                mr_raw = await mcp_client.execute_tool(
                    GITLAB_CREATE_MERGE_REQUEST,
                    {
                        "project_path": project_path,
                        "source_branch": target_branch,
                        "target_branch": base_branch,
                        "title": body.commit_message,
                        "description": f"Automated documentation update for `{body.path}` via Documentation Agent.",
                    },
                    allowed_tools=allowed,
                    agent_name="documentation_agent",
                    auth_token=token,
                    readonly=False,
                )
                if '"status": "error"' not in mr_raw:
                    pr_url = extract_github_url(mr_raw)
            except Exception as exc:
                logger.warning("GitLab MR creation skipped/failed: %s", exc)

        await request.app.state.database.record_audit(
            user_id=effective_user_id,
            event_type="doc_commit",
            selected_agent="documentation_agent",
            status_code=200,
            detail=f"gitlab:{body.owner}/{body.repo}:{body.path}@{target_branch}",
        )

        return CommitDocResponse(
            committed=True,
            owner=body.owner,
            repo=body.repo,
            path=body.path,
            branch=target_branch,
            commit_url=commit_url,
            pr_url=pr_url,
            message=(
                f"Committed `{body.path}` to `{target_branch}` and opened a Merge Request."
                if pr_url
                else f"Committed `{body.path}` to `{target_branch}`."
            ),
        )

    # 1. Create new branch if requested and different from base branch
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
                agent_name="documentation_agent",
                auth_token=token,
                readonly=False,
            )
        except Exception as exc:
            # If the branch already exists, proceed to commit on it; otherwise bubble error cleanly
            if "already exists" not in str(exc).lower() and "422" not in str(exc):
                logger.warning("Branch creation note for %s: %s", target_branch, exc)

    # 2. Fetch existing SHA if file already exists on target_branch
    existing_sha: str | None = None
    try:
        raw_existing = await mcp_client.execute_tool(
            GET_FILE_CONTENTS,
            {
                "owner": body.owner,
                "repo": body.repo,
                "path": body.path,
                "ref": target_branch,
            },
            allowed_tools=allowed,
            agent_name="documentation_agent",
            auth_token=token,
            readonly=True,
        )
        match = _SHA_PATTERN.search(raw_existing)
        if match:
            existing_sha = match.group(1)
    except Exception:
        existing_sha = None

    # 3. Commit the documentation file
    file_args: dict[str, str] = {
        "owner": body.owner,
        "repo": body.repo,
        "path": body.path,
        "content": body.content,
        "message": body.commit_message,
        "branch": target_branch,
    }
    if existing_sha:
        file_args["sha"] = existing_sha

    commit_raw = await mcp_client.execute_tool(
        CREATE_OR_UPDATE_FILE,
        file_args,
        allowed_tools=allowed,
        agent_name="documentation_agent",
        auth_token=token,
        readonly=False,
    )
    if commit_raw.startswith("MCP Tool Error:"):
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=commit_raw)

    commit_url = _extract_github_url(commit_raw)

    # 4. Optionally open a PR when committing to a non-base branch
    pr_url: str | None = None
    if body.open_pr and target_branch != base_branch:
        try:
            pr_raw = await mcp_client.execute_tool(
                CREATE_PULL_REQUEST,
                {
                    "owner": body.owner,
                    "repo": body.repo,
                    "title": body.commit_message,
                    "head": target_branch,
                    "base": base_branch,
                    "body": f"Automated documentation update for `{body.path}` via Documentation Agent.",
                },
                allowed_tools=allowed,
                agent_name="documentation_agent",
                auth_token=token,
                readonly=False,
            )
            if not pr_raw.startswith("MCP Tool Error:"):
                pr_url = _extract_github_url(pr_raw)
        except Exception as exc:
            logger.warning("PR creation skipped/failed after commit: %s", exc)

    logger.info(
        "Committed doc %s/%s:%s on branch %s (pr=%s)",
        body.owner,
        body.repo,
        body.path,
        target_branch,
        bool(pr_url),
    )

    await request.app.state.database.record_audit(
        user_id=effective_user_id,
        event_type="doc_commit",
        selected_agent="documentation_agent",
        status_code=200,
        detail=f"github:{body.owner}/{body.repo}:{body.path}@{target_branch}",
    )

    return CommitDocResponse(
        committed=True,
        owner=body.owner,
        repo=body.repo,
        path=body.path,
        branch=target_branch,
        commit_url=commit_url,
        pr_url=pr_url,
        message=(
            f"Committed `{body.path}` to `{target_branch}` and opened a Pull Request."
            if pr_url
            else f"Committed `{body.path}` to `{target_branch}`."
        ),
    )
