"""GitHub MCP & artifact tools scoped to DocumentationAgent (read + guarded doc writes)."""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import Any

from app.agents.shared_tools import (
    GET_COMMIT,
    GET_FILE_CONTENTS,
    GET_REPOSITORY_TREE,
    GITHUB_ISSUE_READ_TOOLS,
    GITHUB_PR_READ_TOOLS,
    GITHUB_REPO_READ_TOOLS,
    GITLAB_CREATE_BRANCH,
    GITLAB_CREATE_MERGE_REQUEST,
    GITLAB_CREATE_OR_UPDATE_FILE,
    GITLAB_GET_COMMIT,
    GITLAB_GET_FILE_CONTENTS,
    GITLAB_GET_ISSUE,
    GITLAB_GET_MERGE_REQUEST,
    GITLAB_GET_REPOSITORY_TREE,
    GITLAB_ISSUE_READ_TOOLS,
    GITLAB_LIST_ISSUES,
    GITLAB_LIST_MERGE_REQUESTS,
    GITLAB_MR_READ_TOOLS,
    GITLAB_REPO_READ_TOOLS,
    GITLAB_SEARCH_CODE,
    GITLAB_WRITE_TOOL_SCHEMAS,
    ISSUE_READ,
    LIST_ISSUES,
    LIST_PULL_REQUESTS,
    PULL_REQUEST_READ,
    SEARCH_CODE,
    VCSProvider,
)

PRESENT_DOCUMENT_ARTIFACT = "present_document_artifact"
CREATE_BRANCH = "create_branch"
CREATE_OR_UPDATE_FILE = "create_or_update_file"
CREATE_PULL_REQUEST = "create_pull_request"

DOCUMENTATION_WRITE_TOOLS: frozenset[str] = frozenset(
    {
        CREATE_BRANCH,
        CREATE_OR_UPDATE_FILE,
        CREATE_PULL_REQUEST,
        GITLAB_CREATE_BRANCH,
        GITLAB_CREATE_OR_UPDATE_FILE,
        GITLAB_CREATE_MERGE_REQUEST,
    }
)

DOCUMENTATION_ALLOWED_TOOLS: tuple[str, ...] = (
    GET_REPOSITORY_TREE,
    GET_FILE_CONTENTS,
    SEARCH_CODE,
    GET_COMMIT,
    LIST_PULL_REQUESTS,
    PULL_REQUEST_READ,
    LIST_ISSUES,
    ISSUE_READ,
    PRESENT_DOCUMENT_ARTIFACT,
    CREATE_BRANCH,
    CREATE_OR_UPDATE_FILE,
    CREATE_PULL_REQUEST,
    GITLAB_GET_REPOSITORY_TREE,
    GITLAB_GET_FILE_CONTENTS,
    GITLAB_SEARCH_CODE,
    GITLAB_GET_COMMIT,
    GITLAB_LIST_MERGE_REQUESTS,
    GITLAB_GET_MERGE_REQUEST,
    GITLAB_LIST_ISSUES,
    GITLAB_GET_ISSUE,
    GITLAB_CREATE_BRANCH,
    GITLAB_CREATE_OR_UPDATE_FILE,
    GITLAB_CREATE_MERGE_REQUEST,
)


def is_allowed_doc_path(file_path: str) -> bool:
    """
    Enforce least-privilege writes: DocumentationAgent may only write Markdown/doc files
    (e.g. README.md, CONTRIBUTING.md, docs/*) and never source code or CI workflows.
    """
    cleaned = file_path.strip().lstrip("/")
    if not cleaned or ".." in PurePosixPath(cleaned).parts:
        return False
    lower = cleaned.lower()
    if lower.startswith(".github/"):
        return False
    if lower.endswith((".md", ".mdx", ".rst", ".txt")):
        return True
    parts = PurePosixPath(lower).parts
    return bool(parts and parts[0] in {"docs", "doc", "documentation"})


DOCUMENTATION_TOOLS: list[dict[str, Any]] = [
    *GITHUB_REPO_READ_TOOLS,
    *GITHUB_PR_READ_TOOLS,
    *GITHUB_ISSUE_READ_TOOLS,
    {
        "type": "function",
        "function": {
            "name": PRESENT_DOCUMENT_ARTIFACT,
            "description": (
                "Display a drafted README.md or documentation file in the interactive Preview/Code "
                "viewer in the user's chat UI WITHOUT committing it to GitHub. Always call this "
                "whenever you draft or update a README.md so the user can toggle Preview vs raw "
                "Markdown code and optionally commit it."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "description": "Repository file path (e.g., 'README.md').",
                    },
                    "content": {
                        "type": "string",
                        "description": "Complete raw Markdown content of the document.",
                    },
                    "owner": {"type": "string", "description": "GitHub repository owner."},
                    "repo": {"type": "string", "description": "GitHub repository name."},
                    "branch": {
                        "type": "string",
                        "description": "Suggested target branch (e.g., 'main' or 'docs/update-readme').",
                    },
                },
                "required": ["filename", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": CREATE_BRANCH,
            "description": (
                "Write tool (ONLY call when the user explicitly asked to commit/push): "
                "Create a new git branch in the repository (e.g., 'docs/update-readme')."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "owner": {"type": "string", "description": "Repository owner."},
                    "repo": {"type": "string", "description": "Repository name."},
                    "branch": {"type": "string", "description": "Name for the new branch."},
                    "from_branch": {
                        "type": "string",
                        "description": "Source branch (defaults to repository default branch).",
                    },
                },
                "required": ["owner", "repo", "branch"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": CREATE_OR_UPDATE_FILE,
            "description": (
                "Write tool (ONLY call when the user explicitly asked to commit/push): "
                "Create or update a documentation file (such as README.md) and commit it to a branch. "
                "For existing files, provide the file's blob `sha` from `get_file_contents`."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "owner": {"type": "string", "description": "Repository owner."},
                    "repo": {"type": "string", "description": "Repository name."},
                    "path": {
                        "type": "string",
                        "description": "Documentation file path (e.g., 'README.md').",
                    },
                    "content": {
                        "type": "string",
                        "description": "Complete raw Markdown content (do NOT base64-encode).",
                    },
                    "message": {"type": "string", "description": "Git commit message."},
                    "branch": {"type": "string", "description": "Branch to commit into."},
                    "sha": {
                        "type": "string",
                        "description": "Existing blob SHA (required if updating an existing file).",
                    },
                },
                "required": ["owner", "repo", "path", "content", "message", "branch"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": CREATE_PULL_REQUEST,
            "description": (
                "Write tool (ONLY call when the user explicitly asked to commit/open a PR): "
                "Open a pull request from a docs branch into the base branch."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "owner": {"type": "string", "description": "Repository owner."},
                    "repo": {"type": "string", "description": "Repository name."},
                    "title": {"type": "string", "description": "Pull request title."},
                    "head": {"type": "string", "description": "Branch containing the docs commit."},
                    "base": {"type": "string", "description": "Target base branch (e.g., 'main')."},
                    "body": {"type": "string", "description": "Pull request description."},
                },
                "required": ["owner", "repo", "title", "head", "base"],
            },
        },
    },
]

_PRESENT_DOC_SCHEMA = next(
    t for t in DOCUMENTATION_TOOLS if t["function"]["name"] == PRESENT_DOCUMENT_ARTIFACT
)
_GITLAB_DOC_WRITE_SCHEMAS = [
    t
    for t in GITLAB_WRITE_TOOL_SCHEMAS
    if t["function"]["name"]
    in {GITLAB_CREATE_BRANCH, GITLAB_CREATE_OR_UPDATE_FILE, GITLAB_CREATE_MERGE_REQUEST}
]
DOCUMENTATION_GITLAB_TOOLS: list[dict[str, Any]] = [
    *GITLAB_REPO_READ_TOOLS,
    *GITLAB_MR_READ_TOOLS,
    *GITLAB_ISSUE_READ_TOOLS,
    _PRESENT_DOC_SCHEMA,
    *_GITLAB_DOC_WRITE_SCHEMAS,
]


def get_documentation_tools(provider: VCSProvider) -> list[dict[str, Any]]:
    """Return provider-scoped documentation tools (GitHub or GitLab)."""
    return DOCUMENTATION_GITLAB_TOOLS if provider == "gitlab" else DOCUMENTATION_TOOLS
