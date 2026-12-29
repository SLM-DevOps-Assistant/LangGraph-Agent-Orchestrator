"""Read-only GitHub MCP & Sandbox MCP tool schemas scoped strictly to CodeAnalystAgent.

Includes:
  - Repository reading: get_repository_tree, get_file_contents, search_code, get_commit
  - Read-only GitHub Actions CI diagnosis (NO triggering): actions_list, actions_get, get_job_logs
  - Isolated multi-language static analysis & test execution: run_static_analysis, run_repository_tests

Write/mutation and trigger tools (`push_files`, `create_branch`, `actions_run_trigger`, etc.)
are intentionally excluded.
"""

from __future__ import annotations

from typing import Any

GET_REPOSITORY_TREE = "get_repository_tree"
GET_FILE_CONTENTS = "get_file_contents"
SEARCH_CODE = "search_code"
GET_COMMIT = "get_commit"
ACTIONS_LIST = "actions_list"
ACTIONS_GET = "actions_get"
GET_JOB_LOGS = "get_job_logs"
RUN_STATIC_ANALYSIS = "run_static_analysis"
RUN_REPOSITORY_TESTS = "run_repository_tests"

CODE_ANALYST_ALLOWED_TOOLS: tuple[str, ...] = (
    GET_REPOSITORY_TREE,
    GET_FILE_CONTENTS,
    SEARCH_CODE,
    GET_COMMIT,
    ACTIONS_LIST,
    ACTIONS_GET,
    GET_JOB_LOGS,
    RUN_STATIC_ANALYSIS,
    RUN_REPOSITORY_TESTS,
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
    {
        "type": "function",
        "function": {
            "name": ACTIONS_LIST,
            "description": (
                "Read-only: list GitHub Actions workflows, recent workflow runs, or jobs in a run. "
                "Use to check CI/CD status and locate failing runs."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "method": {
                        "type": "string",
                        "enum": ["list_workflows", "list_workflow_runs", "list_workflow_jobs"],
                        "description": "Listing action to perform.",
                    },
                    "owner": {"type": "string", "description": "Repository owner."},
                    "repo": {"type": "string", "description": "Repository name."},
                    "resource_id": {
                        "type": "string",
                        "description": (
                            "Omit for 'list_workflows'. Optional workflow file/ID for 'list_workflow_runs'. "
                            "Required workflow run ID for 'list_workflow_jobs'."
                        ),
                    },
                    "perPage": {"type": "number", "description": "Results per page (e.g., 5 or 10)."},
                },
                "required": ["method", "owner", "repo"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": ACTIONS_GET,
            "description": "Read-only: get details of a specific GitHub Actions workflow, run, or job.",
            "parameters": {
                "type": "object",
                "properties": {
                    "method": {
                        "type": "string",
                        "enum": ["get_workflow", "get_workflow_run", "get_workflow_job"],
                        "description": "Read-only inspection method.",
                    },
                    "owner": {"type": "string", "description": "Repository owner."},
                    "repo": {"type": "string", "description": "Repository name."},
                    "resource_id": {
                        "type": "string",
                        "description": "Workflow file/ID, workflow run ID, or job ID.",
                    },
                },
                "required": ["method", "owner", "repo", "resource_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": GET_JOB_LOGS,
            "description": (
                "Read-only: fetch GitHub Actions workflow job logs to diagnose build or test failures."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "owner": {"type": "string", "description": "Repository owner."},
                    "repo": {"type": "string", "description": "Repository name."},
                    "run_id": {
                        "type": "number",
                        "description": "Workflow run ID (required when `failed_only` is true).",
                    },
                    "job_id": {
                        "type": "number",
                        "description": "Single job ID (when inspecting one specific job).",
                    },
                    "failed_only": {
                        "type": "boolean",
                        "description": "Set true with `run_id` to fetch logs for all failed jobs.",
                    },
                    "return_content": {
                        "type": "boolean",
                        "description": "Set true to return actual log text instead of URLs.",
                    },
                    "tail_lines": {
                        "type": "number",
                        "description": "Number of trailing log lines to return (e.g., 150).",
                    },
                },
                "required": ["owner", "repo"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": RUN_STATIC_ANALYSIS,
            "description": (
                "Run automated multi-language static analysis (Semgrep security/bug rules across 30+ "
                "languages, Lizard cyclomatic complexity metrics, and Ruff for Python) inside an "
                "isolated sandbox on a GitHub repository."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "repo_url": {
                        "type": "string",
                        "description": "Full HTTPS GitHub URL (e.g., https://github.com/owner/repo).",
                    },
                    "branch": {
                        "type": "string",
                        "description": "Optional branch or tag to analyze.",
                    },
                },
                "required": ["repo_url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": RUN_REPOSITORY_TESTS,
            "description": (
                "Auto-detect and run the repository's test suite (Python pytest/unittest, JS/TS npm "
                "test, Go test, C/C++ ctest/make test) inside an isolated sandbox and report results."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "repo_url": {
                        "type": "string",
                        "description": "Full HTTPS GitHub URL (e.g., https://github.com/owner/repo).",
                    },
                    "branch": {
                        "type": "string",
                        "description": "Optional branch or tag to test.",
                    },
                },
                "required": ["repo_url"],
            },
        },
    },
]
