"""Read-only GitHub MCP tools scoped strictly to DocumentationAgent."""

from __future__ import annotations

from typing import Any

from app.agents.shared_tools import (
    GET_COMMIT,
    GET_FILE_CONTENTS,
    GET_REPOSITORY_TREE,
    GITHUB_PR_READ_TOOLS,
    GITHUB_REPO_READ_TOOLS,
    LIST_PULL_REQUESTS,
    PULL_REQUEST_READ,
    SEARCH_CODE,
)

DOCUMENTATION_ALLOWED_TOOLS: tuple[str, ...] = (
    GET_REPOSITORY_TREE,
    GET_FILE_CONTENTS,
    SEARCH_CODE,
    GET_COMMIT,
    LIST_PULL_REQUESTS,
    PULL_REQUEST_READ,
)

DOCUMENTATION_TOOLS: list[dict[str, Any]] = [
    *GITHUB_REPO_READ_TOOLS,
    *GITHUB_PR_READ_TOOLS,
]
