"""Read-only GitHub MCP Server tool schemas scoped strictly to V1 CodeAnalystAgent.

Tool names and parameter schemas match `ghcr.io/github/github-mcp-server` (Dockerfile.mcp).
Write/mutation tools (`push_files`, `create_branch`, `create_pull_request`, etc.) are
intentionally excluded so V1 CodeAnalystAgent remains strictly read-only.
"""

from __future__ import annotations

from typing import Any

GET_REPOSITORY_TREE = "get_repository_tree"
GET_FILE_CONTENTS = "get_file_contents"
SEARCH_CODE = "search_code"
GET_COMMIT = "get_commit"

CODE_ANALYST_ALLOWED_TOOLS: tuple[str, ...] = (
    GET_REPOSITORY_TREE,
    GET_FILE_CONTENTS,
    SEARCH_CODE,
    GET_COMMIT,
)

CODE_ANALYST_TOOLS: list[dict[str, Any]] = [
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
                    "owner": {
                        "type": "string",
                        "description": "Repository owner (username or organization).",
                    },
                    "repo": {
                        "type": "string",
                        "description": "Repository name.",
                    },
                    "recursive": {
                        "type": "boolean",
                        "description": "Set true to list all nested files recursively.",
                    },
                    "tree_sha": {
                        "type": "string",
                        "description": "Optional branch, tag, or commit SHA (defaults to default branch).",
                    },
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
            "description": (
                "Get the contents of a file or directory listing from a GitHub repository."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "owner": {
                        "type": "string",
                        "description": "Repository owner (username or organization).",
                    },
                    "repo": {
                        "type": "string",
                        "description": "Repository name.",
                    },
                    "path": {
                        "type": "string",
                        "description": "Relative path to the file or directory (e.g., 'src/main.py').",
                    },
                    "ref": {
                        "type": "string",
                        "description": "Optional git ref (e.g., branch name or tag).",
                    },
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
                    "query": {
                        "type": "string",
                        "description": "GitHub code search query (e.g., 'FastAPI repo:owner/repo').",
                    },
                    "perPage": {
                        "type": "number",
                        "description": "Number of results per page (1-100).",
                    },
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
                    "owner": {
                        "type": "string",
                        "description": "Repository owner.",
                    },
                    "repo": {
                        "type": "string",
                        "description": "Repository name.",
                    },
                    "sha": {
                        "type": "string",
                        "description": "Commit SHA, branch name, or tag name.",
                    },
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
