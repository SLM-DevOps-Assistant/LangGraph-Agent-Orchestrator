"""GitHub MCP & Sandbox MCP tool schemas scoped to TestDebuggerAgent."""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import Any

from app.agents.shared_tools import (
    GET_COMMIT,
    GET_FILE_CONTENTS,
    GET_REPOSITORY_TREE,
    GITHUB_ISSUE_READ_TOOLS,
    GITHUB_ISSUE_WRITE_TOOL,
    GITHUB_PR_READ_TOOLS,
    GITHUB_REPO_READ_TOOLS,
    GITLAB_CI_READ_TOOLS,
    GITLAB_CREATE_BRANCH,
    GITLAB_CREATE_ISSUE,
    GITLAB_CREATE_MERGE_REQUEST,
    GITLAB_CREATE_OR_UPDATE_FILE,
    GITLAB_GET_COMMIT,
    GITLAB_GET_FILE_CONTENTS,
    GITLAB_GET_ISSUE,
    GITLAB_GET_JOB_LOG,
    GITLAB_GET_MERGE_REQUEST,
    GITLAB_GET_REPOSITORY_TREE,
    GITLAB_ISSUE_READ_TOOLS,
    GITLAB_ISSUE_WRITE_TOOL,
    GITLAB_LIST_ISSUES,
    GITLAB_LIST_MERGE_REQUESTS,
    GITLAB_LIST_PIPELINE_JOBS,
    GITLAB_LIST_PIPELINES,
    GITLAB_MR_READ_TOOLS,
    GITLAB_PUSH_FILES,
    GITLAB_REPO_READ_TOOLS,
    GITLAB_SEARCH_CODE,
    GITLAB_WRITE_TOOL_SCHEMAS,
    ISSUE_READ,
    ISSUE_WRITE,
    LIST_ISSUES,
    LIST_PULL_REQUESTS,
    PULL_REQUEST_READ,
    SEARCH_CODE,
    VCSProvider,
)

ACTIONS_LIST = "actions_list"
GET_JOB_LOGS = "get_job_logs"
RUN_REPOSITORY_TESTS = "run_repository_tests"
VERIFY_PATCH_AND_TESTS = "verify_patch_and_tests"

CREATE_BRANCH = "create_branch"
PUSH_FILES = "push_files"
CREATE_OR_UPDATE_FILE = "create_or_update_file"
CREATE_PULL_REQUEST = "create_pull_request"

TEST_DEBUG_WRITE_TOOLS: frozenset[str] = frozenset(
    {
        CREATE_BRANCH,
        PUSH_FILES,
        CREATE_OR_UPDATE_FILE,
        CREATE_PULL_REQUEST,
        ISSUE_WRITE,
        GITLAB_CREATE_BRANCH,
        GITLAB_PUSH_FILES,
        GITLAB_CREATE_OR_UPDATE_FILE,
        GITLAB_CREATE_MERGE_REQUEST,
        GITLAB_CREATE_ISSUE,
    }
)

TEST_DEBUG_ALLOWED_TOOLS: tuple[str, ...] = (
    GET_REPOSITORY_TREE,
    GET_FILE_CONTENTS,
    SEARCH_CODE,
    GET_COMMIT,
    LIST_PULL_REQUESTS,
    PULL_REQUEST_READ,
    LIST_ISSUES,
    ISSUE_READ,
    ISSUE_WRITE,
    ACTIONS_LIST,
    GET_JOB_LOGS,
    GITLAB_GET_REPOSITORY_TREE,
    GITLAB_GET_FILE_CONTENTS,
    GITLAB_SEARCH_CODE,
    GITLAB_GET_COMMIT,
    GITLAB_LIST_MERGE_REQUESTS,
    GITLAB_GET_MERGE_REQUEST,
    GITLAB_LIST_ISSUES,
    GITLAB_GET_ISSUE,
    GITLAB_CREATE_ISSUE,
    GITLAB_LIST_PIPELINES,
    GITLAB_LIST_PIPELINE_JOBS,
    GITLAB_GET_JOB_LOG,
    RUN_REPOSITORY_TESTS,
    VERIFY_PATCH_AND_TESTS,
    CREATE_BRANCH,
    PUSH_FILES,
    CREATE_OR_UPDATE_FILE,
    CREATE_PULL_REQUEST,
    GITLAB_CREATE_BRANCH,
    GITLAB_PUSH_FILES,
    GITLAB_CREATE_OR_UPDATE_FILE,
    GITLAB_CREATE_MERGE_REQUEST,
)

_FORBIDDEN_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".jks")


def is_allowed_code_or_test_path(file_path: str) -> bool:
    """
    Least-privilege path guard for TestDebuggerAgent and `/api/v1/changes/commit`.
    Allows normal source and test files while strictly blocking:
      - Path traversal (`..`, absolute paths, Windows backslashes)
      - Git internals (`.git/...`)
      - CI/CD workflows (`.github/workflows/...`)
      - Environment & secret files (`.env`, `.env.*`, `*.pem`, `*.key`, `id_rsa*`)
    """
    raw = file_path.strip()
    if not raw or raw.startswith("/") or "\\" in raw:
        return False

    parts = PurePosixPath(raw).parts
    if not parts or ".." in parts:
        return False

    lower = raw.lower()
    if lower == ".git" or lower.startswith(".git/"):
        return False
    if lower.startswith(".github/workflows/") or lower == ".github/workflows":
        return False

    filename = PurePosixPath(lower).name
    if filename == ".env" or filename.startswith(".env.") or filename.startswith("id_rsa"):
        return False
    if filename.endswith(_FORBIDDEN_SUFFIXES):
        return False

    return True


TEST_DEBUG_TOOLS: list[dict[str, Any]] = [
    *GITHUB_REPO_READ_TOOLS,
    *GITHUB_PR_READ_TOOLS,
    *GITHUB_ISSUE_READ_TOOLS,
    GITHUB_ISSUE_WRITE_TOOL,
    {
        "type": "function",
        "function": {
            "name": ACTIONS_LIST,
            "description": (
                "Read-only: list GitHub Actions workflows, recent runs, or jobs to locate "
                "failing CI test runs."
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
                        "description": "Optional workflow ID/file or workflow run ID.",
                    },
                    "perPage": {"type": "number", "description": "Results per page (e.g., 5)."},
                },
                "required": ["method", "owner", "repo"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": GET_JOB_LOGS,
            "description": (
                "Read-only: fetch GitHub Actions job logs for a failed CI run to inspect tracebacks."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "owner": {"type": "string", "description": "Repository owner."},
                    "repo": {"type": "string", "description": "Repository name."},
                    "run_id": {"type": "number", "description": "Workflow run ID."},
                    "job_id": {"type": "number", "description": "Specific job ID."},
                    "failed_only": {
                        "type": "boolean",
                        "description": "Set true with `run_id` to get logs for failed jobs.",
                    },
                    "return_content": {
                        "type": "boolean",
                        "description": "Set true to return actual log text.",
                    },
                    "tail_lines": {"type": "number", "description": "Trailing lines (e.g., 150)."},
                },
                "required": ["owner", "repo"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": RUN_REPOSITORY_TESTS,
            "description": (
                "Run the repository's existing test suite (Python, Java Maven/Gradle, JS/TS, Go, "
                "C/C++) inside an isolated sandbox and measure baseline test pass/fail results "
                "plus line coverage percentage (pytest-cov / JaCoCo / Go cover)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "repo_url": {
                        "type": "string",
                        "description": "Full HTTPS GitHub or GitLab URL (e.g., https://github.com/owner/repo or https://gitlab.com/group/project).",
                    },
                    "branch": {
                        "type": "string",
                        "description": "Optional branch or tag to test.",
                    },
                    "with_coverage": {
                        "type": "boolean",
                        "description": "Set true (default) to collect line coverage metrics.",
                    },
                },
                "required": ["repo_url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": VERIFY_PATCH_AND_TESTS,
            "description": (
                "Apply one or more proposed new/updated test files and/or bug-fix patches on top "
                "of an ephemeral sandbox clone of the repository, then run the full test suite "
                "with coverage. ALWAYS call this to verify your tests and fixes before presenting "
                "or committing them."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "repo_url": {
                        "type": "string",
                        "description": "Full HTTPS GitHub or GitLab URL (e.g., https://github.com/owner/repo or https://gitlab.com/group/project).",
                    },
                    "branch": {
                        "type": "string",
                        "description": "Optional branch or tag to clone before applying files.",
                    },
                    "files": {
                        "type": "array",
                        "description": "Complete file contents to overlay onto the sandbox clone.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "path": {
                                    "type": "string",
                                    "description": "Repository-relative path (e.g., 'tests/test_app.py').",
                                },
                                "content": {
                                    "type": "string",
                                    "description": "Complete raw file content.",
                                },
                            },
                            "required": ["path", "content"],
                        },
                    },
                    "with_coverage": {
                        "type": "boolean",
                        "description": "Set true (default) to measure post-patch line coverage.",
                    },
                },
                "required": ["repo_url", "files"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": CREATE_BRANCH,
            "description": (
                "Write tool (ONLY call when the user explicitly asked to commit/push/open a PR): "
                "Create a new git branch (e.g., 'test/add-tests' or 'fix/discount-bug')."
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
            "name": PUSH_FILES,
            "description": (
                "Write tool (ONLY call when the user explicitly asked to commit/push/open a PR): "
                "Commit one or more verified test/fix files atomically in a single commit on a branch."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "owner": {"type": "string", "description": "Repository owner."},
                    "repo": {"type": "string", "description": "Repository name."},
                    "branch": {"type": "string", "description": "Target branch name."},
                    "message": {"type": "string", "description": "Git commit message."},
                    "files": {
                        "type": "array",
                        "description": "Files to create or update in one commit.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "path": {"type": "string", "description": "File path in repo."},
                                "content": {"type": "string", "description": "Complete file text."},
                            },
                            "required": ["path", "content"],
                        },
                    },
                },
                "required": ["owner", "repo", "branch", "files", "message"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": CREATE_OR_UPDATE_FILE,
            "description": (
                "Write tool (ONLY call when the user explicitly asked to commit/push): "
                "Create or update a single verified source/test file on a branch."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "owner": {"type": "string", "description": "Repository owner."},
                    "repo": {"type": "string", "description": "Repository name."},
                    "path": {"type": "string", "description": "Repository-relative file path."},
                    "content": {"type": "string", "description": "Complete raw file content."},
                    "message": {"type": "string", "description": "Git commit message."},
                    "branch": {"type": "string", "description": "Target branch name."},
                    "sha": {"type": "string", "description": "Optional existing blob SHA."},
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
                "Open a pull request from the new test/fix branch into the base branch."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "owner": {"type": "string", "description": "Repository owner."},
                    "repo": {"type": "string", "description": "Repository name."},
                    "title": {"type": "string", "description": "Pull request title."},
                    "head": {"type": "string", "description": "Branch containing the commit(s)."},
                    "base": {"type": "string", "description": "Base branch (e.g., 'main')."},
                    "body": {"type": "string", "description": "Pull request description."},
                },
                "required": ["owner", "repo", "title", "head", "base"],
            },
        },
    },
]

_TD_SANDBOX_SCHEMAS = [
    t
    for t in TEST_DEBUG_TOOLS
    if t["function"]["name"] in {RUN_REPOSITORY_TESTS, VERIFY_PATCH_AND_TESTS}
]
TEST_DEBUG_GITLAB_TOOLS: list[dict[str, Any]] = [
    *GITLAB_REPO_READ_TOOLS,
    *GITLAB_MR_READ_TOOLS,
    *GITLAB_ISSUE_READ_TOOLS,
    GITLAB_ISSUE_WRITE_TOOL,
    *GITLAB_CI_READ_TOOLS,
    *_TD_SANDBOX_SCHEMAS,
    *GITLAB_WRITE_TOOL_SCHEMAS,
]


def get_test_debug_tools(provider: VCSProvider) -> list[dict[str, Any]]:
    """Return provider-scoped Test & Debug tools (GitHub or GitLab)."""
    return TEST_DEBUG_GITLAB_TOOLS if provider == "gitlab" else TEST_DEBUG_TOOLS
