"""Shared MCP tool schemas (GitHub, GitLab parity, Issues, and Public Docker Hub) + provider helpers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from app.agents.project_context import extract_project_repo_url
from app.api.v1.endpoints.auth import gitlab_token_key
from app.infrastructure.token_store import TokenStoreProtocol

VCSProvider = Literal["github", "gitlab"]

# ── GitHub Tool Names ────────────────────────────────────────────────────────
GET_REPOSITORY_TREE = "get_repository_tree"
GET_FILE_CONTENTS = "get_file_contents"
SEARCH_CODE = "search_code"
GET_COMMIT = "get_commit"
LIST_PULL_REQUESTS = "list_pull_requests"
PULL_REQUEST_READ = "pull_request_read"
LIST_ISSUES = "list_issues"
ISSUE_READ = "issue_read"
ISSUE_WRITE = "issue_write"

# ── GitLab Tool Names (Full Parity with GitHub MCP + Issues) ─────────────────
GITLAB_GET_REPOSITORY_TREE = "gitlab_get_repository_tree"
GITLAB_GET_FILE_CONTENTS = "gitlab_get_file_contents"
GITLAB_SEARCH_CODE = "gitlab_search_code"
GITLAB_GET_COMMIT = "gitlab_get_commit"
GITLAB_LIST_MERGE_REQUESTS = "gitlab_list_merge_requests"
GITLAB_GET_MERGE_REQUEST = "gitlab_get_merge_request"
GITLAB_LIST_ISSUES = "gitlab_list_issues"
GITLAB_GET_ISSUE = "gitlab_get_issue"
GITLAB_CREATE_ISSUE = "gitlab_create_issue"
GITLAB_LIST_PIPELINES = "gitlab_list_pipelines"
GITLAB_LIST_PIPELINE_JOBS = "gitlab_list_pipeline_jobs"
GITLAB_GET_JOB_LOG = "gitlab_get_job_log"
GITLAB_CREATE_BRANCH = "gitlab_create_branch"
GITLAB_PUSH_FILES = "gitlab_push_files"
GITLAB_CREATE_OR_UPDATE_FILE = "gitlab_create_or_update_file"
GITLAB_CREATE_MERGE_REQUEST = "gitlab_create_merge_request"

# ── Docker Hub Tool Names (Public Read-Only Only) ────────────────────────────
DOCKERHUB_SEARCH_IMAGES = "dockerhub_search_images"
DOCKERHUB_GET_REPOSITORY = "dockerhub_get_repository"
DOCKERHUB_LIST_TAGS = "dockerhub_list_tags"


def detect_vcs_provider(
    messages: Sequence[Any],
    *,
    metadata: dict[str, Any] | None = None,
) -> VCSProvider:
    """
    Detect whether the active conversation targets GitLab or GitHub by inspecting
    recent user messages, falling back to the active Project's bound repository URL.
    Defaults to `'github'` when no GitLab reference is present.
    """
    for msg in reversed(messages):
        if getattr(msg, "type", None) != "human":
            continue
        text = str(getattr(msg, "content", "") or "").lower()
        if "gitlab.com" in text or "gitlab" in text or "merge request" in text:
            return "gitlab"
        if "github.com" in text or "github" in text:
            return "github"

    project_repo = (extract_project_repo_url(metadata) or "").lower()
    if "gitlab.com" in project_repo or "gitlab" in project_repo:
        return "gitlab"
    return "github"


async def resolve_provider_token(
    state: dict[str, Any],
    token_store: TokenStoreProtocol | None,
    provider: VCSProvider,
) -> tuple[str | None, bool]:
    """Resolve per-user OAuth token for the active VCS provider (`github` or `gitlab`)."""
    metadata = state.get("metadata") or {}
    if provider == "gitlab":
        explicit = metadata.get("gitlab_token")
        if isinstance(explicit, str) and explicit.strip():
            return explicit.strip(), True
        user_id = metadata.get("user_id")
        if user_id and token_store is not None:
            record = await token_store.get_token(gitlab_token_key(str(user_id)))
            if record is not None:
                return record.access_token, True
        return None, False

    explicit = metadata.get("github_token")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip(), True
    user_id = metadata.get("user_id")
    if user_id and token_store is not None:
        record = await token_store.get_token(str(user_id))
        if record is not None:
            return record.access_token, True
    return None, False


_AUTH_FAILURE_SIGNALS: tuple[str, ...] = (
    "401",
    "403",
    "404",
    "not found",
    "unauthorized",
    "bad credentials",
    "authentication failed",
    "could not read username",
    "repository not found",
)
_SUCCESS_PAYLOAD_MARKERS: tuple[str, ...] = (
    "successfully downloaded",
    '"status": "completed"',
    '"semgrep":',
    '"complexity":',
    '"tree":',
    '"findings":',
    '"counts":',
)


def looks_like_private_repo_error(text: str, *, user_has_oauth: bool = False) -> bool:
    """
    Detect upstream VCS/git auth or private-repo 404 failures without falsely matching
    normal source files or completed static-analysis findings that mention '404' or 'error'.
    When `user_has_oauth` is True, only explicit credential failures (401/Bad credentials)
    trigger re-authentication.
    """
    lower = text.lower()
    if any(marker in lower for marker in _SUCCESS_PAYLOAD_MARKERS):
        return False
    if "401" in lower or "bad credentials" in lower or "authentication failed" in lower:
        return True
    if user_has_oauth:
        return False
    if "error" not in lower and "not found" not in lower and "unauthorized" not in lower:
        return False
    return any(signal in lower for signal in _AUTH_FAILURE_SIGNALS)


# ── GitHub Read Tool Schemas ─────────────────────────────────────────────────

GITHUB_REPO_READ_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": GET_REPOSITORY_TREE,
            "description": (
                "Get the tree structure (files and directories) of a GitHub repository. "
                "Call this first to understand the project layout before reading individual files."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "owner": {"type": "string", "description": "Repository owner (user or org)."},
                    "repo": {"type": "string", "description": "Repository name."},
                    "recursive": {
                        "type": "boolean",
                        "description": "Set true to list all nested files recursively.",
                    },
                    "tree_sha": {"type": "string", "description": "Optional branch, tag, or commit SHA."},
                    "path_filter": {
                        "type": "string",
                        "description": "Optional path prefix to narrow the tree (e.g., 'src/').",
                    },
                },
                "required": ["owner", "repo"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": GET_FILE_CONTENTS,
            "description": "Get the contents of a file or directory listing from a GitHub repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "owner": {"type": "string", "description": "Repository owner."},
                    "repo": {"type": "string", "description": "Repository name."},
                    "path": {"type": "string", "description": "Relative path (e.g., 'src/main.py')."},
                    "ref": {"type": "string", "description": "Optional git branch or tag name."},
                },
                "required": ["owner", "repo", "path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": SEARCH_CODE,
            "description": (
                "Search for specific symbols, functions, or patterns inside a GitHub repository "
                "(include `repo:owner/repo` in the query)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "GitHub code search query."},
                    "perPage": {"type": "number", "description": "Results per page (1-100)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": GET_COMMIT,
            "description": "Get details and changed files for a specific commit or branch tip.",
            "parameters": {
                "type": "object",
                "properties": {
                    "owner": {"type": "string", "description": "Repository owner."},
                    "repo": {"type": "string", "description": "Repository name."},
                    "sha": {"type": "string", "description": "Commit SHA, branch name, or tag name."},
                    "detail": {
                        "type": "string",
                        "enum": ["none", "stats", "full_patch"],
                        "description": "Detail level for changed files (default: 'stats').",
                    },
                },
                "required": ["owner", "repo", "sha"],
            },
        },
    },
]

GITHUB_PR_READ_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": LIST_PULL_REQUESTS,
            "description": "Read-only: list pull requests in a GitHub repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "owner": {"type": "string", "description": "Repository owner."},
                    "repo": {"type": "string", "description": "Repository name."},
                    "state": {"type": "string", "enum": ["open", "closed", "all"]},
                    "perPage": {"type": "number", "description": "Number of PRs to return."},
                },
                "required": ["owner", "repo"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": PULL_REQUEST_READ,
            "description": (
                "Read-only: inspect a single GitHub pull request (metadata, diff, changed files, "
                "commits, comments, or CI check runs)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "method": {
                        "type": "string",
                        "enum": [
                            "get",
                            "get_diff",
                            "get_files",
                            "get_commits",
                            "get_check_runs",
                            "get_reviews",
                            "get_review_comments",
                            "get_comments",
                        ],
                    },
                    "owner": {"type": "string"},
                    "repo": {"type": "string"},
                    "pullNumber": {"type": "number"},
                    "perPage": {"type": "number"},
                },
                "required": ["method", "owner", "repo", "pullNumber"],
            },
        },
    },
]

GITHUB_ISSUE_READ_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": LIST_ISSUES,
            "description": "Read-only: list issues in a GitHub repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "owner": {"type": "string"},
                    "repo": {"type": "string"},
                    "state": {"type": "string", "enum": ["OPEN", "CLOSED"]},
                    "perPage": {"type": "number"},
                },
                "required": ["owner", "repo"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": ISSUE_READ,
            "description": "Read-only: inspect a single GitHub issue (details, comments, labels).",
            "parameters": {
                "type": "object",
                "properties": {
                    "method": {"type": "string", "enum": ["get", "get_comments", "get_labels"]},
                    "owner": {"type": "string"},
                    "repo": {"type": "string"},
                    "issue_number": {"type": "number"},
                },
                "required": ["method", "owner", "repo", "issue_number"],
            },
        },
    },
]

GITHUB_ISSUE_WRITE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": ISSUE_WRITE,
        "description": (
            "Write tool (ONLY call when the user explicitly asks to open/update a GitHub issue): "
            "Create or update an issue in a GitHub repository."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "method": {"type": "string", "enum": ["create", "update"]},
                "owner": {"type": "string"},
                "repo": {"type": "string"},
                "title": {"type": "string"},
                "body": {"type": "string"},
                "labels": {"type": "array", "items": {"type": "string"}},
                "issue_number": {"type": "number"},
            },
            "required": ["method", "owner", "repo"],
        },
    },
}

# ── GitLab Tool Schemas (Full Parity with GitHub MCP + Issues) ───────────────

GITLAB_REPO_READ_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": GITLAB_GET_REPOSITORY_TREE,
            "description": "List files and directories in a GitLab repository (`project_path` e.g. 'group/repo').",
            "parameters": {
                "type": "object",
                "properties": {
                    "project_path": {"type": "string", "description": "GitLab path e.g. 'owner/repo' or 'group/sub/repo'."},
                    "ref": {"type": "string", "description": "Optional branch, tag, or commit SHA."},
                    "path": {"type": "string", "description": "Optional subdirectory filter."},
                    "recursive": {"type": "boolean"},
                },
                "required": ["project_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": GITLAB_GET_FILE_CONTENTS,
            "description": "Read a file's contents from a GitLab repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "project_path": {"type": "string"},
                    "file_path": {"type": "string", "description": "Relative file path (e.g., 'src/app.py')."},
                    "ref": {"type": "string", "description": "Optional branch or commit SHA."},
                },
                "required": ["project_path", "file_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": GITLAB_SEARCH_CODE,
            "description": "Search for code symbols or patterns inside a GitLab repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "project_path": {"type": "string"},
                    "query": {"type": "string"},
                    "per_page": {"type": "number"},
                },
                "required": ["project_path", "query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": GITLAB_GET_COMMIT,
            "description": "Inspect a specific commit or branch tip in a GitLab repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "project_path": {"type": "string"},
                    "sha": {"type": "string"},
                },
                "required": ["project_path", "sha"],
            },
        },
    },
]

GITLAB_MR_READ_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": GITLAB_LIST_MERGE_REQUESTS,
            "description": "Read-only: list merge requests in a GitLab repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "project_path": {"type": "string"},
                    "state": {"type": "string", "enum": ["opened", "closed", "merged", "all"]},
                    "per_page": {"type": "number"},
                },
                "required": ["project_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": GITLAB_GET_MERGE_REQUEST,
            "description": "Read-only: inspect a GitLab merge request (details, diff, commits, or pipelines).",
            "parameters": {
                "type": "object",
                "properties": {
                    "project_path": {"type": "string"},
                    "mr_iid": {"type": "number", "description": "Merge request IID (e.g., 1)."},
                    "method": {
                        "type": "string",
                        "enum": ["get", "get_diff", "get_commits", "get_pipelines"],
                    },
                },
                "required": ["project_path", "mr_iid"],
            },
        },
    },
]

GITLAB_ISSUE_READ_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": GITLAB_LIST_ISSUES,
            "description": "Read-only: list issues in a GitLab repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "project_path": {"type": "string"},
                    "state": {"type": "string", "enum": ["opened", "closed", "all"]},
                    "per_page": {"type": "number"},
                },
                "required": ["project_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": GITLAB_GET_ISSUE,
            "description": "Read-only: get details and comments for a specific GitLab issue.",
            "parameters": {
                "type": "object",
                "properties": {
                    "project_path": {"type": "string"},
                    "issue_iid": {"type": "number"},
                },
                "required": ["project_path", "issue_iid"],
            },
        },
    },
]

GITLAB_ISSUE_WRITE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": GITLAB_CREATE_ISSUE,
        "description": "Write tool (ONLY on explicit user request): create an issue in a GitLab repository.",
        "parameters": {
            "type": "object",
            "properties": {
                "project_path": {"type": "string"},
                "title": {"type": "string"},
                "description": {"type": "string"},
                "labels": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["project_path", "title"],
        },
    },
}

GITLAB_CI_READ_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": GITLAB_LIST_PIPELINES,
            "description": "Read-only: list recent GitLab CI/CD pipelines for a repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "project_path": {"type": "string"},
                    "per_page": {"type": "number"},
                },
                "required": ["project_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": GITLAB_LIST_PIPELINE_JOBS,
            "description": "Read-only: list jobs inside a GitLab CI/CD pipeline.",
            "parameters": {
                "type": "object",
                "properties": {
                    "project_path": {"type": "string"},
                    "pipeline_id": {"type": "number"},
                },
                "required": ["project_path", "pipeline_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": GITLAB_GET_JOB_LOG,
            "description": "Read-only: fetch trailing logs for a GitLab CI/CD job to diagnose failures.",
            "parameters": {
                "type": "object",
                "properties": {
                    "project_path": {"type": "string"},
                    "job_id": {"type": "number"},
                    "tail_lines": {"type": "number"},
                },
                "required": ["project_path", "job_id"],
            },
        },
    },
]

GITLAB_WRITE_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": GITLAB_CREATE_BRANCH,
            "description": "Write tool (ONLY on explicit user request): create a new GitLab branch.",
            "parameters": {
                "type": "object",
                "properties": {
                    "project_path": {"type": "string"},
                    "branch": {"type": "string"},
                    "ref": {"type": "string", "description": "Source branch (e.g., 'main')."},
                },
                "required": ["project_path", "branch"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": GITLAB_PUSH_FILES,
            "description": "Write tool (ONLY on explicit user request): atomically commit one or more files to a GitLab branch.",
            "parameters": {
                "type": "object",
                "properties": {
                    "project_path": {"type": "string"},
                    "branch": {"type": "string"},
                    "commit_message": {"type": "string"},
                    "files": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "path": {"type": "string"},
                                "content": {"type": "string"},
                            },
                            "required": ["path", "content"],
                        },
                    },
                },
                "required": ["project_path", "branch", "commit_message", "files"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": GITLAB_CREATE_OR_UPDATE_FILE,
            "description": "Write tool (ONLY on explicit user request): create or update a single file on a GitLab branch.",
            "parameters": {
                "type": "object",
                "properties": {
                    "project_path": {"type": "string"},
                    "file_path": {"type": "string"},
                    "content": {"type": "string"},
                    "commit_message": {"type": "string"},
                    "branch": {"type": "string"},
                },
                "required": ["project_path", "file_path", "content", "commit_message", "branch"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": GITLAB_CREATE_MERGE_REQUEST,
            "description": "Write tool (ONLY on explicit user request): open a GitLab Merge Request.",
            "parameters": {
                "type": "object",
                "properties": {
                    "project_path": {"type": "string"},
                    "source_branch": {"type": "string"},
                    "target_branch": {"type": "string"},
                    "title": {"type": "string"},
                    "description": {"type": "string"},
                },
                "required": ["project_path", "source_branch", "title"],
            },
        },
    },
]

# ── Docker Hub Public Read-Only Tool Schemas ─────────────────────────────────

DOCKERHUB_PUBLIC_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": DOCKERHUB_SEARCH_IMAGES,
            "description": (
                "Public read-only Docker Hub search: find official and community public container "
                "images by keyword (e.g., 'eclipse-temurin', 'python', 'nginx')."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Image search keyword."},
                    "page_size": {"type": "number", "description": "Max results (1-25)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": DOCKERHUB_GET_REPOSITORY,
            "description": (
                "Public read-only Docker Hub lookup: get metadata (official status, pulls, last "
                "updated) for a public repository (e.g., 'python' or 'library/maven' or 'org/img'). "
                "Private repositories are intentionally NOT accessible because no PATs are collected."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "repository": {"type": "string", "description": "Image name e.g. 'python' or 'org/image'."},
                },
                "required": ["repository"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": DOCKERHUB_LIST_TAGS,
            "description": (
                "Public read-only Docker Hub tag lookup: list real available tags, digests, sizes, "
                "and architectures for a public image so Dockerfiles use verified pinned tags. "
                "Private repositories are refused for security reasons (no PATs collected)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "repository": {"type": "string", "description": "Image name e.g. 'eclipse-temurin' or 'python'."},
                    "name_filter": {"type": "string", "description": "Optional tag substring filter (e.g., '3.12-slim' or '17-jre')."},
                    "page_size": {"type": "number", "description": "Max tags to return (1-50)."},
                },
                "required": ["repository"],
            },
        },
    },
]
