"""GitHub MCP & Sandbox MCP tool schemas and path guards scoped to DevOpsAgent."""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import Any

from app.agents.shared_tools import (
    DOCKERHUB_GET_REPOSITORY,
    DOCKERHUB_LIST_TAGS,
    DOCKERHUB_PUBLIC_TOOLS,
    DOCKERHUB_SEARCH_IMAGES,
    GET_COMMIT,
    GET_FILE_CONTENTS,
    GET_REPOSITORY_TREE,
    GITHUB_ISSUE_READ_TOOLS,
    GITHUB_PR_READ_TOOLS,
    GITHUB_REPO_READ_TOOLS,
    GITLAB_CI_READ_TOOLS,
    GITLAB_CREATE_BRANCH,
    GITLAB_CREATE_MERGE_REQUEST,
    GITLAB_CREATE_OR_UPDATE_FILE,
    GITLAB_GET_COMMIT,
    GITLAB_GET_FILE_CONTENTS,
    GITLAB_GET_ISSUE,
    GITLAB_GET_JOB_LOG,
    GITLAB_GET_MERGE_REQUEST,
    GITLAB_GET_REPOSITORY_TREE,
    GITLAB_ISSUE_READ_TOOLS,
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
    LIST_ISSUES,
    LIST_PULL_REQUESTS,
    PULL_REQUEST_READ,
    SEARCH_CODE,
    VCSProvider,
)

ACTIONS_LIST = "actions_list"
GET_JOB_LOGS = "get_job_logs"
VALIDATE_DEVOPS_CONFIGS = "validate_devops_configs"

CREATE_BRANCH = "create_branch"
PUSH_FILES = "push_files"
CREATE_OR_UPDATE_FILE = "create_or_update_file"
CREATE_PULL_REQUEST = "create_pull_request"

DEVOPS_WRITE_TOOLS: frozenset[str] = frozenset(
    {
        CREATE_BRANCH,
        PUSH_FILES,
        CREATE_OR_UPDATE_FILE,
        CREATE_PULL_REQUEST,
        GITLAB_CREATE_BRANCH,
        GITLAB_PUSH_FILES,
        GITLAB_CREATE_OR_UPDATE_FILE,
        GITLAB_CREATE_MERGE_REQUEST,
    }
)

DEVOPS_ALLOWED_TOOLS: tuple[str, ...] = (
    GET_REPOSITORY_TREE,
    GET_FILE_CONTENTS,
    SEARCH_CODE,
    GET_COMMIT,
    LIST_PULL_REQUESTS,
    PULL_REQUEST_READ,
    LIST_ISSUES,
    ISSUE_READ,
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
    GITLAB_LIST_PIPELINES,
    GITLAB_LIST_PIPELINE_JOBS,
    GITLAB_GET_JOB_LOG,
    DOCKERHUB_SEARCH_IMAGES,
    DOCKERHUB_GET_REPOSITORY,
    DOCKERHUB_LIST_TAGS,
    VALIDATE_DEVOPS_CONFIGS,
    CREATE_BRANCH,
    PUSH_FILES,
    CREATE_OR_UPDATE_FILE,
    CREATE_PULL_REQUEST,
    GITLAB_CREATE_BRANCH,
    GITLAB_PUSH_FILES,
    GITLAB_CREATE_OR_UPDATE_FILE,
    GITLAB_CREATE_MERGE_REQUEST,
)

_ALLOWED_ENV_TEMPLATES = {".env.example", ".env.sample", ".env.template"}
_DEVOPS_DIRS = {"k8s", "kubernetes", "deploy", "deployment", "infra", "helm", "ops", "nginx"}
_DEVOPS_EXACT_NAMES = {
    "dockerfile",
    ".dockerignore",
    ".gitlab-ci.yml",
    "docker-compose.yml",
    "docker-compose.yaml",
    "compose.yml",
    "compose.yaml",
    "nginx.conf",
    "procfile",
    "render.yaml",
    "fly.toml",
    "makefile",
    ".env.example",
    ".env.sample",
    ".env.template",
}


def is_allowed_devops_path(file_path: str) -> bool:
    """
    Least-privilege path allow-list for DevOpsAgent:
      - Permits Dockerfiles, .dockerignore, Compose files, GitHub Actions workflows,
        Kubernetes/deploy/infra/helm/nginx configs, Makefile, and .env.example templates.
      - Strictly blocks application source code, real .env files, private keys, .git/, and `..`.
    """
    raw = file_path.strip()
    if not raw or raw.startswith("/") or "\\" in raw:
        return False
    posix = PurePosixPath(raw)
    if posix.is_absolute() or ".." in posix.parts:
        return False

    lower = raw.lower()
    name = posix.name.lower()

    if lower == ".git" or lower.startswith(".git/"):
        return False
    if name.endswith((".pem", ".key", ".p12", ".pfx", ".jks")) or name.startswith("id_rsa"):
        return False
    if (name == ".env" or name.startswith(".env.")) and name not in _ALLOWED_ENV_TEMPLATES:
        return False

    if name in _DEVOPS_EXACT_NAMES:
        return True
    if name.startswith("dockerfile.") or name.endswith(".dockerfile"):
        return True
    if (name.startswith("docker-compose.") or name.startswith("compose.")) and name.endswith(
        (".yml", ".yaml")
    ):
        return True
    if name.startswith("nginx") and name.endswith(".conf"):
        return True
    if lower.startswith(".github/workflows/") and lower.endswith((".yml", ".yaml")):
        return True
    if posix.parts and posix.parts[0].lower() in _DEVOPS_DIRS:
        return name.endswith((".yml", ".yaml", ".conf", ".json", ".toml", ".tpl", ".sh"))
    return False


DEVOPS_TOOLS: list[dict[str, Any]] = [
    *GITHUB_REPO_READ_TOOLS,
    *GITHUB_PR_READ_TOOLS,
    *GITHUB_ISSUE_READ_TOOLS,
    *DOCKERHUB_PUBLIC_TOOLS,
    {
        "type": "function",
        "function": {
            "name": ACTIONS_LIST,
            "description": (
                "Read-only: list GitHub Actions workflows, recent workflow runs, or jobs to "
                "inspect CI/CD pipeline status."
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
                "Read-only: fetch GitHub Actions workflow job logs to diagnose CI/CD failures."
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
                        "description": "Set true with `run_id` to inspect failed jobs.",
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
            "name": VALIDATE_DEVOPS_CONFIGS,
            "description": (
                "Validate existing or proposed DevOps/CI/Deployment configs inside an isolated "
                "sandbox using hadolint (Dockerfiles), actionlint + shellcheck (GitHub Actions), "
                "YAML/schema checks (Compose & Kubernetes), and Semgrep IaC security rules. "
                "Call with empty `files` to audit existing configs, or pass proposed `files` to "
                "verify every generated config before presenting or committing it."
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
                        "description": "Optional branch or tag to check out.",
                    },
                    "files": {
                        "type": "array",
                        "description": (
                            "Optional proposed DevOps files to overlay before validating. "
                            "Omit or pass [] to audit existing repo configs."
                        ),
                        "items": {
                            "type": "object",
                            "properties": {
                                "path": {
                                    "type": "string",
                                    "description": "DevOps path (e.g., 'Dockerfile', '.github/workflows/ci.yml').",
                                },
                                "content": {
                                    "type": "string",
                                    "description": "Complete raw file content.",
                                },
                            },
                            "required": ["path", "content"],
                        },
                    },
                },
                "required": ["repo_url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": CREATE_BRANCH,
            "description": (
                "Write tool (ONLY call when the user explicitly asked to commit/push/open a PR): "
                "Create a new git branch (e.g., 'devops/add-docker-and-ci')."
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
                "Commit one or more validated DevOps/CI/Deployment files atomically in one commit."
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
                        "description": "Validated DevOps files to create or update in one commit.",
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
                "Create or update a single validated DevOps/CI/Deployment file on a branch."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "owner": {"type": "string", "description": "Repository owner."},
                    "repo": {"type": "string", "description": "Repository name."},
                    "path": {"type": "string", "description": "DevOps file path in repo."},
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
                "Open a pull request from the new DevOps branch into the base branch."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "owner": {"type": "string", "description": "Repository owner."},
                    "repo": {"type": "string", "description": "Repository name."},
                    "title": {"type": "string", "description": "Pull request title."},
                    "head": {"type": "string", "description": "Branch containing the DevOps commit."},
                    "base": {"type": "string", "description": "Target base branch (e.g., 'main')."},
                    "body": {"type": "string", "description": "Pull request description."},
                },
                "required": ["owner", "repo", "title", "head", "base"],
            },
        },
    },
]

_VALIDATE_SCHEMA = next(
    t for t in DEVOPS_TOOLS if t["function"]["name"] == VALIDATE_DEVOPS_CONFIGS
)
DEVOPS_GITLAB_TOOLS: list[dict[str, Any]] = [
    *GITLAB_REPO_READ_TOOLS,
    *GITLAB_MR_READ_TOOLS,
    *GITLAB_ISSUE_READ_TOOLS,
    *GITLAB_CI_READ_TOOLS,
    *DOCKERHUB_PUBLIC_TOOLS,
    _VALIDATE_SCHEMA,
    *GITLAB_WRITE_TOOL_SCHEMAS,
]


def get_devops_tools(provider: VCSProvider) -> list[dict[str, Any]]:
    """Return provider-scoped DevOps tools (GitHub or GitLab) plus public Docker Hub tools."""
    return DEVOPS_GITLAB_TOOLS if provider == "gitlab" else DEVOPS_TOOLS
