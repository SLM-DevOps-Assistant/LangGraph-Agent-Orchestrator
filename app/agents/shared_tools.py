"""Shared read-only GitHub MCP tool schemas reusable across specialist agents."""

from __future__ import annotations

from typing import Any

GET_REPOSITORY_TREE = "get_repository_tree"
GET_FILE_CONTENTS = "get_file_contents"
SEARCH_CODE = "search_code"
GET_COMMIT = "get_commit"
LIST_PULL_REQUESTS = "list_pull_requests"
PULL_REQUEST_READ = "pull_request_read"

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
                    "tree_sha": {
                        "type": "string",
                        "description": "Optional branch, tag, or commit SHA.",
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
            "description": "Get the contents of a file or directory listing from a GitHub repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "owner": {"type": "string", "description": "Repository owner."},
                    "repo": {"type": "string", "description": "Repository name."},
                    "path": {
                        "type": "string",
                        "description": "Relative path to the file or directory (e.g., 'src/main.py').",
                    },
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
                    "query": {
                        "type": "string",
                        "description": "GitHub code search query (e.g., 'FastAPI repo:owner/repo').",
                    },
                    "perPage": {"type": "number", "description": "Number of results per page (1-100)."},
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
                    "state": {
                        "type": "string",
                        "enum": ["open", "closed", "all"],
                        "description": "Filter PRs by state (default: 'open').",
                    },
                    "perPage": {"type": "number", "description": "Number of PRs to return (e.g., 10)."},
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
                "Read-only: inspect a single pull request (metadata, git diff, changed files, "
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
                        "description": (
                            "PR read action: 'get' for title/body/branch, 'get_diff' for exact unified "
                            "diff, 'get_files' for changed file list, 'get_check_runs' for CI checks."
                        ),
                    },
                    "owner": {"type": "string", "description": "Repository owner."},
                    "repo": {"type": "string", "description": "Repository name."},
                    "pullNumber": {"type": "number", "description": "Pull request number (e.g., 1)."},
                    "perPage": {"type": "number", "description": "Results per page (optional)."},
                },
                "required": ["method", "owner", "repo", "pullNumber"],
            },
        },
    },
]
