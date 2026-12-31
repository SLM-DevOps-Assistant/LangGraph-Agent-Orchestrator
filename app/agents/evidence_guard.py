"""Shared evidence-gate helpers preventing compact SLMs from exiting prematurely."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage

from app.agents.project_context import extract_project_context, parse_repo_owner_name
from app.agents.shared_tools import (
    DOCKERHUB_GET_REPOSITORY,
    DOCKERHUB_LIST_TAGS,
    DOCKERHUB_SEARCH_IMAGES,
    GET_COMMIT,
    GET_FILE_CONTENTS,
    GET_REPOSITORY_TREE,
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
    GITLAB_LIST_ISSUES,
    GITLAB_LIST_MERGE_REQUESTS,
    GITLAB_LIST_PIPELINE_JOBS,
    GITLAB_LIST_PIPELINES,
    GITLAB_PUSH_FILES,
    GITLAB_SEARCH_CODE,
    ISSUE_READ,
    ISSUE_WRITE,
    LIST_ISSUES,
    LIST_PULL_REQUESTS,
    PULL_REQUEST_READ,
    SEARCH_CODE,
    VCSProvider,
)
from app.core.logging import get_logger
from app.infrastructure.llm_client import LLMClientProtocol
from app.infrastructure.streaming import suppress_token_stream

GUARD_TOOL_CALL_PREFIX = "call_guard_"
MAX_GUARD_RECOVERIES = 2
_logger = get_logger("agents.evidence_guard")

_FILE_READ_TOOLS = frozenset(
    {
        GET_FILE_CONTENTS,
        GITLAB_GET_FILE_CONTENTS,
        PULL_REQUEST_READ,
        GITLAB_GET_MERGE_REQUEST,
    }
)

_REPO_URL_RE = re.compile(
    r"https?://(?:www\.)?(?:github\.com|gitlab\.com)/[^\s\"'<>)}\]]+",
    re.IGNORECASE,
)
_CAPABILITY_QUESTION_RE = re.compile(
    r"^\s*(?:what\s+(?:is|are)\s+(?:your|ur)\s+role|who\s+are\s+you|"
    r"what\s+can\s+(?:you|u)\s+do|help)\b",
    re.IGNORECASE,
)
_REFUSAL_OR_AUTH_TEXT_RE = re.compile(
    r"\b(?:read-only|cannot\s+push|cannot\s+trigger|connect\s+github|connect\s+gitlab|"
    r"oauth|not\s+authorized|permission\s+denied)\b",
    re.IGNORECASE,
)
_BARE_DISMISSAL_SET = frozenset(
    {
        "",
        "no issues found",
        "no issues were found",
        "no issues detected",
        "no problems found",
        "no problems detected",
        "no errors found",
        "no vulnerabilities found",
        "no security issues found",
        "no bugs found",
        "no critical issues found",
        "nothing found",
        "looks good",
        "none",
    }
)
_PATH_TOKEN_RE = re.compile(r"([A-Za-z0-9_.\-/]+?\.[A-Za-z0-9]+|Dockerfile(?:\.[A-Za-z0-9_-]+)?)")

SHALLOW_DISCOVERY_TOOLS: frozenset[str] = frozenset(
    {
        GET_REPOSITORY_TREE,
        LIST_PULL_REQUESTS,
        LIST_ISSUES,
        "actions_list",
        GITLAB_GET_REPOSITORY_TREE,
        GITLAB_LIST_MERGE_REQUESTS,
        GITLAB_LIST_ISSUES,
        GITLAB_LIST_PIPELINES,
        GITLAB_LIST_PIPELINE_JOBS,
    }
)

SUBSTANTIVE_EVIDENCE_TOOLS: frozenset[str] = frozenset(
    {
        GET_FILE_CONTENTS,
        PULL_REQUEST_READ,
        SEARCH_CODE,
        GET_COMMIT,
        ISSUE_READ,
        ISSUE_WRITE,
        "actions_get",
        "get_job_logs",
        "run_static_analysis",
        "run_repository_tests",
        "run_trivy_scan",
        "validate_devops_configs",
        "verify_patch_and_tests",
        "present_document_artifact",
        "create_branch",
        "push_files",
        "create_or_update_file",
        "create_pull_request",
        DOCKERHUB_SEARCH_IMAGES,
        DOCKERHUB_GET_REPOSITORY,
        DOCKERHUB_LIST_TAGS,
        GITLAB_GET_FILE_CONTENTS,
        GITLAB_GET_MERGE_REQUEST,
        GITLAB_SEARCH_CODE,
        GITLAB_GET_COMMIT,
        GITLAB_GET_ISSUE,
        GITLAB_CREATE_ISSUE,
        GITLAB_GET_JOB_LOG,
        GITLAB_CREATE_BRANCH,
        GITLAB_PUSH_FILES,
        GITLAB_CREATE_OR_UPDATE_FILE,
        GITLAB_CREATE_MERGE_REQUEST,
    }
)

_IGNORED_PATH_SUFFIXES = (
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".svg",
    ".ico",
    ".webp",
    ".woff",
    ".woff2",
    ".ttf",
    ".eot",
    ".pdf",
    ".zip",
    ".tar",
    ".gz",
    ".lock",
    ".pyc",
)
_IGNORED_EXACT_NAMES = frozenset(
    {
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "poetry.lock",
        "cargo.lock",
        "mvnw",
        "mvnw.cmd",
        "gradlew",
        "gradlew.bat",
    }
)
_CWE_TOKEN_RE = re.compile(r"\bCWE-\d+\b", re.IGNORECASE)


@dataclass(frozen=True)
class RepoTarget:
    """Resolved VCS repository target for an active conversation turn."""

    provider: VCSProvider
    owner: str
    repo: str
    repo_url: str
    branch: str | None = None


@dataclass(frozen=True)
class ExecutionSummary:
    """Summary of executed tools and guard recoveries recorded in agent state."""

    executed_tools: tuple[str, ...]
    failed_tools: tuple[str, ...]
    shallow_ran: bool
    substantive_ran: bool
    has_block_or_auth: bool
    guard_recoveries: int
    tree_payloads: tuple[str, ...]


def extract_repo_target(
    messages: Sequence[BaseMessage],
    metadata: dict[str, Any] | None,
    provider: VCSProvider,
) -> RepoTarget | None:
    """Extract the active GitHub/GitLab repository target from messages or project metadata."""
    for msg in reversed(messages):
        if getattr(msg, "type", None) != "human":
            continue
        text = str(getattr(msg, "content", "") or "")
        match = _REPO_URL_RE.search(text)
        if match:
            raw_url = match.group(0).rstrip(".,;:)")
            owner, repo = parse_repo_owner_name(raw_url)
            if owner and repo:
                host = "gitlab.com" if "gitlab.com" in raw_url.lower() else "github.com"
                resolved_provider: VCSProvider = "gitlab" if host == "gitlab.com" else "github"
                return RepoTarget(
                    provider=resolved_provider,
                    owner=owner,
                    repo=repo,
                    repo_url=f"https://{host}/{owner}/{repo}",
                    branch=None,
                )

    ctx = extract_project_context(metadata)
    if ctx and ctx.get("owner") and ctx.get("repo") and ctx.get("repoUrl"):
        return RepoTarget(
            provider=provider,
            owner=str(ctx["owner"]),
            repo=str(ctx["repo"]),
            repo_url=str(ctx["repoUrl"]),
            branch=str(ctx["defaultBranch"]) if ctx.get("defaultBranch") else None,
        )
    return None


def collect_execution_summary(messages: Sequence[BaseMessage]) -> ExecutionSummary:
    """Inspect conversation messages to summarize successful tool usage and tree outputs."""
    tool_id_to_name: dict[str, str] = {}
    guard_recoveries = 0

    for msg in messages:
        if getattr(msg, "type", None) != "ai":
            continue
        tool_calls = getattr(msg, "tool_calls", None) or []
        if any(str(tc.get("id", "")).startswith(GUARD_TOOL_CALL_PREFIX) for tc in tool_calls):
            guard_recoveries += 1
        for tc in tool_calls:
            tc_id = str(tc.get("id", ""))
            tc_name = str(tc.get("name", ""))
            if tc_id and tc_name:
                tool_id_to_name[tc_id] = tc_name

    executed: list[str] = []
    failed_tools: list[str] = []
    tree_payloads: list[str] = []
    has_block_or_auth = False

    for msg in messages:
        if getattr(msg, "type", None) != "tool":
            continue
        content = str(getattr(msg, "content", "") or "")
        tc_id = str(getattr(msg, "tool_call_id", "") or "")
        tool_name = tool_id_to_name.get(tc_id, "")
        if (
            content.startswith("PermissionError:")
            or "[AUTH_REQUIRED]" in content
            or "Tool call budget exhausted." in content
        ):
            has_block_or_auth = True
            if tool_name:
                failed_tools.append(tool_name)
            continue
        if (
            content.startswith("ToolExecutionError ")
            or content.startswith("MCP Tool Error:")
            or "Upstream Sandbox MCP error:" in content
        ):
            if tool_name:
                failed_tools.append(tool_name)
            continue
        if tool_name:
            executed.append(tool_name)
            if tool_name in {GET_REPOSITORY_TREE, GITLAB_GET_REPOSITORY_TREE}:
                tree_payloads.append(content)

    shallow_ran = any(t in SHALLOW_DISCOVERY_TOOLS for t in executed)
    substantive_ran = any(t in SUBSTANTIVE_EVIDENCE_TOOLS for t in executed)

    return ExecutionSummary(
        executed_tools=tuple(executed),
        failed_tools=tuple(failed_tools),
        shallow_ran=shallow_ran,
        substantive_ran=substantive_ran,
        has_block_or_auth=has_block_or_auth,
        guard_recoveries=guard_recoveries,
        tree_payloads=tuple(tree_payloads),
    )


def _latest_human_prompt(messages: Sequence[BaseMessage]) -> str:
    for msg in reversed(messages):
        if getattr(msg, "type", None) == "human":
            return str(getattr(msg, "content", "") or "").strip()
    return ""


_EMPTY_FENCE_RE = re.compile(r"```[a-zA-Z0-9_-]*\s*```", re.DOTALL)


def _is_leaked_tool_call_text(text: str) -> bool:
    """Detect raw JSON/XML tool-call blocks leaked by an SLM as plain assistant text."""
    stripped = text.strip()
    lower = stripped.lower()
    if "<tool_call>" in lower or "<function_calls>" in lower or "｜dsml｜" in lower:
        return True
    return stripped.startswith(("```json", "{")) and (
        '"arguments"' in lower or '"function"' in lower or '"name"' in lower
    )


def is_bare_no_issues_reply(text: str) -> bool:
    """Return True when the model emitted an ungrounded boilerplate dismissal or empty fence."""
    cleaned = _EMPTY_FENCE_RE.sub("", text).strip()
    normalized = cleaned.rstrip(".!").lower()
    if normalized in _BARE_DISMISSAL_SET:
        return True
    if not cleaned.startswith("#") and len(cleaned) < 160:
        return any(
            phrase in normalized
            for phrase in (
                "no issues found",
                "no issues detected",
                "no problems found",
                "no vulnerabilities found",
                "no security issues found",
            )
        )
    return False


def extract_ranked_repo_paths(
    tree_payloads: Sequence[str],
    agent_name: str,
    limit: int = 3,
) -> list[str]:
    """Extract and rank highest-signal repository file paths from tree tool outputs."""
    candidates: list[str] = []
    seen: set[str] = set()

    for payload in tree_payloads:
        paths = _parse_paths_from_tree_payload(payload)
        for path in paths:
            cleaned = path.strip().lstrip("./")
            if not cleaned or cleaned in seen or _should_ignore_path(cleaned):
                continue
            seen.add(cleaned)
            candidates.append(cleaned)

    candidates.sort(key=lambda p: (_score_path(p, agent_name), len(p), p))
    return candidates[:limit]


def _parse_paths_from_tree_payload(payload: str) -> list[str]:
    stripped = payload.strip()
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            data = json.loads(stripped)
            items = data.get("tree", data) if isinstance(data, dict) else data
            if isinstance(items, list):
                paths: list[str] = []
                for entry in items:
                    if isinstance(entry, str):
                        paths.append(entry)
                    elif isinstance(entry, dict):
                        if entry.get("type") in (None, "blob", "file"):
                            path = entry.get("path") or entry.get("name")
                            if isinstance(path, str):
                                paths.append(path)
                if paths:
                    return paths
        except json.JSONDecodeError:
            pass
    return _PATH_TOKEN_RE.findall(payload)


def _should_ignore_path(path: str) -> bool:
    lower = path.lower()
    name = PurePosixPath(lower).name
    if any(part in {".git", "node_modules", "__pycache__", ".venv", "dist", "build"} for part in lower.split("/")):
        return True
    if name in _IGNORED_EXACT_NAMES or lower.endswith(_IGNORED_PATH_SUFFIXES):
        return True
    return False


def _score_path(path: str, agent_name: str) -> int:
    lower = path.lower()
    name = PurePosixPath(lower).name

    is_devops_file = (
        name.startswith("dockerfile")
        or name.startswith("docker-compose")
        or name.startswith("compose.")
        or lower.startswith(".github/workflows/")
        or name == ".gitlab-ci.yml"
        or name.endswith(".tf")
        or any(seg in lower for seg in ("k8s/", "helm/", "charts/", "terraform/", "deploy/"))
    )
    is_test_file = (
        name.startswith("test_")
        or name.endswith(("_test.py", "_test.go", "test.java", "tests.java"))
        or ".test." in name
        or ".spec." in name
        or lower.startswith("tests/")
        or "/src/test/" in f"/{lower}"
    )
    is_manifest = name in {
        "requirements.txt",
        "pyproject.toml",
        "package.json",
        "go.mod",
        "pom.xml",
        "build.gradle",
    }
    is_entrypoint = name in {"main.py", "app.py", "server.py", "index.ts", "index.js", "main.go"}
    is_source = name.endswith((".py", ".ts", ".tsx", ".js", ".go", ".java", ".tf", ".sh", ".ipynb"))

    if agent_name == "devops_agent":
        if is_devops_file:
            return 0
        if is_manifest:
            return 1
        if is_entrypoint:
            return 2
        return 3 if is_source else 4

    if agent_name == "test_debug_agent":
        if is_test_file:
            return 0
        if is_entrypoint or is_source:
            return 1
        return 2 if is_manifest else 4

    if agent_name == "documentation_agent":
        if name == "readme.md":
            return 0
        if is_manifest or is_devops_file:
            return 1
        return 2 if is_entrypoint or is_source else 4

    # Default (code_analyst): prefer core source/config files, workflows, Terraform, and manifests.
    if is_entrypoint or name.endswith(".tf") or lower.startswith(".github/workflows/"):
        return 0
    if is_devops_file or is_source:
        return 1
    if is_manifest:
        return 2
    return 3 if name == "readme.md" else 4


def _make_tree_call(target: RepoTarget, idx: int) -> dict[str, Any]:
    if target.provider == "gitlab":
        args: dict[str, Any] = {"project_path": f"{target.owner}/{target.repo}", "recursive": True}
        if target.branch:
            args["ref"] = target.branch
        return {"id": f"{GUARD_TOOL_CALL_PREFIX}{idx}_tree", "name": GITLAB_GET_REPOSITORY_TREE, "args": args}
    args = {"owner": target.owner, "repo": target.repo, "recursive": True}
    if target.branch:
        args["tree_sha"] = target.branch
    return {"id": f"{GUARD_TOOL_CALL_PREFIX}{idx}_tree", "name": GET_REPOSITORY_TREE, "args": args}


def _make_file_call(target: RepoTarget, path: str, idx: int) -> dict[str, Any]:
    if target.provider == "gitlab":
        args: dict[str, Any] = {"project_path": f"{target.owner}/{target.repo}", "file_path": path}
        if target.branch:
            args["ref"] = target.branch
        return {"id": f"{GUARD_TOOL_CALL_PREFIX}{idx}_file", "name": GITLAB_GET_FILE_CONTENTS, "args": args}
    args = {"owner": target.owner, "repo": target.repo, "path": path}
    if target.branch:
        args["ref"] = target.branch
    return {"id": f"{GUARD_TOOL_CALL_PREFIX}{idx}_file", "name": GET_FILE_CONTENTS, "args": args}


def maybe_recover_with_evidence(
    *,
    agent_name: str,
    state: dict[str, Any],
    ai_message: AIMessage,
    provider: VCSProvider,
    max_tool_calls: int,
    allowed_tools: Sequence[str],
) -> AIMessage | None:
    """
    If a compact SLM stops prematurely on a repository task without inspecting source code or
    running analysis tools, synthesize a bounded batch of real read/analysis tool calls instead.
    """
    if ai_message.tool_calls or state.get("auth_required"):
        return None

    tool_calls_so_far = int(state.get("tool_call_count", 0))
    remaining_budget = max_tool_calls - tool_calls_so_far
    if remaining_budget <= 0:
        return None

    messages: Sequence[BaseMessage] = state.get("messages") or ()
    latest_prompt = _latest_human_prompt(messages)
    reply_text = str(ai_message.content or "")

    if _CAPABILITY_QUESTION_RE.search(latest_prompt) or _REFUSAL_OR_AUTH_TEXT_RE.search(reply_text):
        return None

    summary = collect_execution_summary(messages)
    if summary.has_block_or_auth or summary.guard_recoveries >= MAX_GUARD_RECOVERIES:
        return None

    target = extract_repo_target(messages, state.get("metadata"), provider)
    if target is None:
        return None

    digest_preview = extract_tool_evidence_digest(messages)
    ungrounded_cwe = _has_ungrounded_cwe_claims(reply_text, digest_preview)
    leaked_tool_json = _is_leaked_tool_call_text(reply_text)
    false_clean = _is_false_clean_reply(reply_text, digest_preview)
    stripped_reply = reply_text.strip()
    shallow_only = (
        summary.shallow_ran
        and not summary.substantive_ran
        and (
            is_bare_no_issues_reply(reply_text)
            or ungrounded_cwe
            or leaked_tool_json
            or false_clean
            or agent_name == "documentation_agent"
            or (not stripped_reply.startswith("#") and len(stripped_reply) < 240)
        )
    )
    missing_files_on_dismissal = (
        not any(t in _FILE_READ_TOOLS for t in summary.executed_tools)
        and (
            is_bare_no_issues_reply(reply_text)
            or ungrounded_cwe
            or leaked_tool_json
            or false_clean
        )
    )
    zero_tool_dismissal = (
        len(summary.executed_tools) == 0
        and agent_name in {"code_analyst", "devops_agent"}
        and (is_bare_no_issues_reply(reply_text) or leaked_tool_json)
    )
    if not (shallow_only or missing_files_on_dismissal or zero_tool_dismissal):
        return None

    allowed = set(allowed_tools)
    failed_set = set(summary.failed_tools)
    planned_calls: list[dict[str, Any]] = []
    idx = 0

    def _add_call(call: dict[str, Any]) -> None:
        if (
            len(planned_calls) < remaining_budget
            and call["name"] in allowed
            and call["name"] not in failed_set
        ):
            planned_calls.append(call)

    ranked_paths = extract_ranked_repo_paths(
        summary.tree_payloads,
        agent_name,
        limit=2 if agent_name == "code_analyst" else 3,
    )

    if agent_name == "code_analyst":
        if "run_static_analysis" not in summary.executed_tools:
            args: dict[str, Any] = {"repo_url": target.repo_url}
            if target.branch:
                args["branch"] = target.branch
            _add_call(
                {
                    "id": f"{GUARD_TOOL_CALL_PREFIX}{idx}_static",
                    "name": "run_static_analysis",
                    "args": args,
                }
            )
            idx += 1
        if "run_trivy_scan" not in summary.executed_tools:
            t_args: dict[str, Any] = {"repo_url": target.repo_url}
            if target.branch:
                t_args["branch"] = target.branch
            _add_call(
                {
                    "id": f"{GUARD_TOOL_CALL_PREFIX}{idx}_trivy",
                    "name": "run_trivy_scan",
                    "args": t_args,
                }
            )
            idx += 1

    elif agent_name == "devops_agent":
        if "validate_devops_configs" not in summary.executed_tools:
            args = {"repo_url": target.repo_url, "files": []}
            if target.branch:
                args["branch"] = target.branch
            _add_call(
                {
                    "id": f"{GUARD_TOOL_CALL_PREFIX}{idx}_validate",
                    "name": "validate_devops_configs",
                    "args": args,
                }
            )
            idx += 1

    elif agent_name == "test_debug_agent":
        if "run_repository_tests" not in summary.executed_tools:
            args = {"repo_url": target.repo_url}
            if target.branch:
                args["branch"] = target.branch
            _add_call(
                {
                    "id": f"{GUARD_TOOL_CALL_PREFIX}{idx}_tests",
                    "name": "run_repository_tests",
                    "args": args,
                }
            )
            idx += 1

    if agent_name in {"code_analyst", "devops_agent", "test_debug_agent", "documentation_agent"}:
        if not summary.tree_payloads:
            _add_call(_make_tree_call(target, idx))
            idx += 1
        for path in ranked_paths:
            _add_call(_make_file_call(target, path, idx))
            idx += 1

    if not planned_calls:
        return None

    return AIMessage(content="", tool_calls=planned_calls)


def build_grounded_synthesis_prompt() -> str:
    """Follow-up instruction forcing concrete tool-grounded synthesis over PrimeVul bias."""
    return (
        "You now have actual file contents and/or sandbox analysis outputs in the tool messages "
        "above. Write a thorough, specific engineering response grounded strictly in those tool "
        "outputs. List the exact files inspected, quote any findings/warnings/misconfigurations "
        "or explain what each file configures, and NEVER answer with just 'No issues found.'."
    )


_UNTRUSTED_WRAPPER_RE = re.compile(
    r"^<untrusted_external_data\b[^>]*>\s*(.*?)\s*</untrusted_external_data>$",
    re.DOTALL | re.IGNORECASE,
)
_DOWNLOAD_PATH_RE = re.compile(r"--- repo://[^/\s]+/[^/\s]+/sha/[^/\s]+/contents/([^\s]+)\s+---")
_CONTRADICTION_PHRASES = (
    "no issues found",
    "no issues detected",
    "no issues identified",
    "no security vulnerabilities identified",
    "no vulnerabilities found",
    "no security issues found",
    "no security recommendations identified",
)


@dataclass(frozen=True)
class ToolEvidenceDigest:
    """Structured findings and file evidence parsed deterministically from tool outputs."""

    repo_url: str | None
    tools_run: tuple[str, ...]
    files_read: tuple[str, ...]
    file_snippets: tuple[tuple[str, str], ...]
    repo_paths: tuple[str, ...]
    files_analyzed: int | None
    total_nloc: int | None
    average_ccn: float | None
    static_analysis_ran: bool
    trivy_ran: bool
    tool_errors: tuple[str, ...]
    findings: tuple[dict[str, str], ...]
    test_runs: tuple[dict[str, Any], ...] = ()


def _extract_relevant_test_output(raw_output: str, limit: int = 1200) -> str:
    """Keep concise high-signal test failure, assertion, and summary lines without build noise."""
    noise_substrings = (
        "please refer to",
        "to see the full stack trace",
        "re-run maven",
        "for more information about the errors",
        "[help 1]",
        "mojoFailureException".lower(),
        "-> [help",
        "dump files",
        "at org.junit.",
        "at java.base/",
    )
    lines: list[str] = []
    for raw in raw_output.splitlines():
        s = raw.strip()
        low = s.lower()
        if not s or low in {"[error]", "[info]", "[warning]"}:
            continue
        if any(noise in low for noise in noise_substrings):
            continue
        lines.append(s)
    if not lines:
        return ""
    markers = (
        "tests run:",
        "failure",
        "failed",
        "assertion",
        "expected",
        "traceback",
        "build failure",
        "short test summary",
        "error:",
        "[error]",
    )
    highlighted = [line for line in lines if any(m in line.lower() for m in markers)]
    selected = "\n".join(highlighted[:8]) if highlighted else "\n".join(lines[-8:])
    if len(selected) <= limit:
        return selected
    return selected[: limit - 20] + "\n... [truncated]"


def _unwrap_tool_payload(content: str) -> str:
    stripped = content.strip()
    match = _UNTRUSTED_WRAPPER_RE.match(stripped)
    return match.group(1).strip() if match else stripped


def extract_tool_evidence_digest(messages: Sequence[BaseMessage]) -> ToolEvidenceDigest:
    """Parse real findings, metrics, and read file paths from executed ToolMessages."""
    tool_id_to_meta: dict[str, tuple[str, dict[str, Any]]] = {}
    for msg in messages:
        if getattr(msg, "type", None) != "ai":
            continue
        for tc in getattr(msg, "tool_calls", None) or []:
            tc_id = str(tc.get("id", ""))
            tc_name = str(tc.get("name", ""))
            tc_args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
            if tc_id and tc_name:
                tool_id_to_meta[tc_id] = (tc_name, tc_args)

    repo_url: str | None = None
    tools_run: list[str] = []
    files_read: list[str] = []
    file_snippets: list[tuple[str, str]] = []
    repo_paths: list[str] = []
    seen_files: set[str] = set()
    files_analyzed: int | None = None
    total_nloc: int | None = None
    average_ccn: float | None = None
    static_analysis_ran = False
    trivy_ran = False
    tool_errors: list[str] = []
    findings: list[dict[str, str]] = []
    test_runs: list[dict[str, Any]] = []

    for msg in messages:
        if getattr(msg, "type", None) != "tool":
            continue
        tc_id = str(getattr(msg, "tool_call_id", "") or "")
        tool_name, tool_args = tool_id_to_meta.get(tc_id, ("", {}))
        raw_content = str(getattr(msg, "content", "") or "")
        if (
            raw_content.startswith("ToolExecutionError ")
            or raw_content.startswith("MCP Tool Error:")
            or "Upstream Sandbox MCP error:" in raw_content
        ):
            tool_errors.append(raw_content.splitlines()[0][:240])
            continue
        if tool_name and tool_name not in tools_run:
            tools_run.append(tool_name)
        payload = _unwrap_tool_payload(raw_content)

        if tool_name in {GET_REPOSITORY_TREE, GITLAB_GET_REPOSITORY_TREE}:
            for p in _parse_paths_from_tree_payload(payload):
                if p not in repo_paths:
                    repo_paths.append(p)
            continue

        if tool_name in {GET_FILE_CONTENTS, GITLAB_GET_FILE_CONTENTS}:
            path_match = _DOWNLOAD_PATH_RE.search(payload)
            path = (
                path_match.group(1)
                if path_match
                else str(tool_args.get("path") or tool_args.get("file_path") or "").strip()
            )
            if path and path not in seen_files:
                seen_files.add(path)
                files_read.append(path)
                file_snippets.append((path, payload[:2500]))
            continue

        if tool_name not in {
            "run_static_analysis",
            "run_trivy_scan",
            "validate_devops_configs",
            "run_repository_tests",
            "verify_patch_and_tests",
        }:
            continue

        try:
            data = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict):
            continue
        if not repo_url and isinstance(data.get("repo_url"), str):
            repo_url = data["repo_url"]
        if tool_name in {"run_repository_tests", "verify_patch_and_tests"}:
            exit_code = data.get("exit_code")
            default_status = "passed" if exit_code == 0 else "failed"
            test_runs.append(
                {
                    "tool": tool_name,
                    "status": str(data.get("status") or default_status).lower(),
                    "stack": str(data.get("detected_stack") or ""),
                    "command": str(data.get("command") or ""),
                    "exit_code": exit_code,
                    "excerpt": _extract_relevant_test_output(str(data.get("output") or "")),
                }
            )
            continue
        if tool_name == "validate_devops_configs":
            static_analysis_ran = True
        if tool_name == "run_static_analysis":
            static_analysis_ran = True
        if tool_name == "run_trivy_scan":
            trivy_ran = True
            if isinstance(data.get("findings"), list):
                for item in data["findings"]:
                    if isinstance(item, dict):
                        msg_text = str(item.get("title") or item.get("description") or "").strip()
                        res_text = str(item.get("resolution") or "").strip()
                        combined = f"{msg_text}. {res_text}".strip(". ") if res_text else msg_text
                        findings.append(
                            {
                                "tool": "trivy",
                                "severity": str(item.get("severity") or "HIGH").upper(),
                                "rule_id": str(item.get("rule_id") or "trivy"),
                                "file": str(item.get("target") or "."),
                                "line": str(item.get("start_line") or "?"),
                                "cwe": "",
                                "message": combined,
                            }
                        )
            continue

        if not repo_url and isinstance(data.get("repo_url"), str):
            repo_url = data["repo_url"]

        comp = data.get("complexity")
        if isinstance(comp, dict):
            if isinstance(comp.get("files_analyzed"), int):
                files_analyzed = comp["files_analyzed"]
            if isinstance(comp.get("total_nloc"), int):
                total_nloc = comp["total_nloc"]
            if isinstance(comp.get("average_ccn"), (int, float)):
                average_ccn = float(comp["average_ccn"])

        semgrep = data.get("semgrep")
        if isinstance(semgrep, dict) and isinstance(semgrep.get("findings"), list):
            for item in semgrep["findings"]:
                if isinstance(item, dict):
                    cwe_val = item.get("cwe")
                    cwe_str = (
                        ", ".join(str(c) for c in cwe_val)
                        if isinstance(cwe_val, list)
                        else str(cwe_val or "")
                    )
                    findings.append(
                        {
                            "tool": "semgrep",
                            "severity": str(item.get("severity") or "WARNING").upper(),
                            "rule_id": str(item.get("rule_id") or item.get("rule") or "semgrep"),
                            "file": str(item.get("file") or item.get("path") or "."),
                            "line": str(item.get("line") or item.get("start_line") or "?"),
                            "cwe": cwe_str,
                            "message": str(item.get("message") or "").strip(),
                        }
                    )

        ruff = data.get("ruff")
        if isinstance(ruff, dict) and isinstance(ruff.get("findings"), list):
            for item in ruff["findings"]:
                if isinstance(item, dict):
                    findings.append(
                        {
                            "tool": "ruff",
                            "severity": "WARNING",
                            "rule_id": str(item.get("code") or item.get("rule") or "ruff"),
                            "file": str(item.get("filename") or item.get("file") or "."),
                            "line": str(item.get("line") or "?"),
                            "cwe": "",
                            "message": str(item.get("message") or "").strip(),
                        }
                    )

        for key in ("hadolint", "actionlint", "semgrep_iac", "yaml_checks"):
            section = data.get(key)
            raw_items = (
                (section.get("findings") or section.get("issues"))
                if isinstance(section, dict)
                else data.get("issues")
            )
            if isinstance(raw_items, list):
                for item in raw_items:
                    if isinstance(item, dict):
                        findings.append(
                            {
                                "tool": key,
                                "severity": str(item.get("level") or item.get("severity") or "WARNING").upper(),
                                "rule_id": str(item.get("code") or item.get("rule_id") or key),
                                "file": str(item.get("file") or item.get("path") or "."),
                                "line": str(item.get("line") or "?"),
                                "cwe": "",
                                "message": str(item.get("message") or "").strip(),
                            }
                        )
                    elif isinstance(item, str) and item.strip():
                        findings.append(
                            {
                                "tool": key,
                                "severity": "WARNING",
                                "rule_id": key,
                                "file": ".",
                                "line": "?",
                                "cwe": "",
                                "message": item.strip(),
                            }
                        )

    deduped_findings: list[dict[str, str]] = []
    seen_finding_keys: set[tuple[str, str, str, str]] = set()
    for item in findings:
        key = (
            item.get("tool", ""),
            item.get("rule_id", ""),
            item.get("file", ""),
            item.get("line", ""),
        )
        if key not in seen_finding_keys:
            seen_finding_keys.add(key)
            deduped_findings.append(item)

    return ToolEvidenceDigest(
        repo_url=repo_url,
        tools_run=tuple(tools_run),
        files_read=tuple(files_read),
        file_snippets=tuple(file_snippets),
        repo_paths=tuple(repo_paths[:30]),
        files_analyzed=files_analyzed,
        total_nloc=total_nloc,
        average_ccn=average_ccn,
        static_analysis_ran=static_analysis_ran,
        trivy_ran=trivy_ran,
        tool_errors=tuple(tool_errors),
        findings=tuple(deduped_findings[:20]),
        test_runs=tuple(test_runs),
    )


def _has_ungrounded_cwe_claims(reply_text: str, digest: ToolEvidenceDigest) -> bool:
    """
    Detect hallucinated CWE classifications (e.g. PrimeVul C/C++ CWE-119/CWE-125 claimed on
    Java/batch files) when no executed tool finding reported those CWEs.
    """
    claimed = {m.upper() for m in _CWE_TOKEN_RE.findall(reply_text)}
    if not claimed:
        return False
    evidence_cwes: set[str] = set()
    for f in digest.findings:
        evidence_cwes.update(m.upper() for m in _CWE_TOKEN_RE.findall(f.get("cwe", "")))
        evidence_cwes.update(m.upper() for m in _CWE_TOKEN_RE.findall(f.get("message", "")))
    return bool(claimed - evidence_cwes) and not digest.files_read


def _has_repetitive_loop(text: str) -> bool:
    """Detect degenerate SLM token-generation loops (e.g. same rule/line repeated 3+ times)."""
    counts: dict[str, int] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if len(line) < 12:
            continue
        counts[line] = counts.get(line, 0) + 1
        if counts[line] >= 3:
            return True
    return False


def _is_false_clean_reply(reply_text: str, digest: ToolEvidenceDigest) -> bool:
    if is_bare_no_issues_reply(reply_text):
        return True
    if _has_ungrounded_cwe_claims(reply_text, digest) or _is_leaked_tool_call_text(reply_text):
        return True
    stripped_low = reply_text.lstrip().lower()
    if stripped_low.startswith("```suggestion") or _has_repetitive_loop(reply_text):
        return True
    if digest.findings:
        lower = reply_text.lower()
        if any(phrase in lower for phrase in _CONTRADICTION_PHRASES):
            return True
        mentions_any_finding = any(
            f["file"].lower() in lower or f["rule_id"].lower() in lower
            for f in digest.findings
        )
        if not mentions_any_finding and len(reply_text.strip()) < 260:
            return True
    if digest.test_runs:
        has_failed_run = any(
            r.get("status") != "passed" or (r.get("exit_code") not in (None, 0))
            for r in digest.test_runs
        )
        lower = reply_text.lower()
        if has_failed_run and (
            any(p in lower for p in _CONTRADICTION_PHRASES)
            or "all tests pass" in lower
            or "tests passed" in lower
        ):
            return True
    return False


def _build_test_debug_prompt(digest: ToolEvidenceDigest) -> str:
    sections: list[str] = []
    for run in digest.test_runs:
        header = (
            f"Tool `{run['tool']}` ({run['stack'] or 'unknown'}): status={run['status']}, "
            f"command=`{run['command']}`, exit_code={run['exit_code']}"
        )
        excerpt = run.get("excerpt") or "(no output captured)"
        sections.append(f"{header}\n{excerpt}")
    code_snippets = [
        (p, c)
        for p, c in digest.file_snippets
        if not p.lower().endswith((".xml", ".json", ".toml", ".txt", ".md"))
    ] or list(digest.file_snippets[:2])
    ordered_snippets = sorted(
        code_snippets[:3],
        key=lambda item: ("test" in item[0].lower(), item[0]),
    )
    for path, content in ordered_snippets:
        cleaned = _DOWNLOAD_PATH_RE.sub("", _unwrap_tool_payload(content)).strip()
        sections.append(f"=== {path} ===\n{cleaned}")
    joined = "\n\n".join(sections)
    return (
        "Answer in clean Markdown (do NOT emit 'Fix (unified diff):' or ```suggestion):\n"
        "- **Root Cause:** Explain in 1-2 sentences what the failing test expected and why the implementation method failed.\n"
        "- **Fix:** Show only the corrected implementation method inside a fenced code block (e.g. ```java or ```python).\n"
        "Never suggest disabling or changing unrelated tests.\n\n"
        f"{joined}"
    )


def _build_fix_prompt(digest: ToolEvidenceDigest) -> str:
    numbered = "\n".join(
        f"{idx}. [{f['severity']}] `{f['file']}:{f['line']}` ({f['rule_id']}): {f['message'][:220]}"
        for idx, f in enumerate(digest.findings[:10], start=1)
    )
    return (
        "For each of the warnings/findings below, explain the risk in 1 sentence and provide the "
        f"exact code or configuration fix:\n\n{numbered}"
    )


def _build_architecture_summary_prompt(digest: ToolEvidenceDigest) -> str:
    sections: list[str] = []
    if digest.repo_paths:
        sections.append(f"Repository paths ({len(digest.repo_paths)} shown): {list(digest.repo_paths[:20])}")
    for path, content in digest.file_snippets[:3]:
        sections.append(f"--- {path} ---\n{content}")
    joined = "\n\n".join(sections)
    return (
        "Describe in clear Markdown:\n"
        "1. What this repository builds and its main components.\n"
        "2. Key configurations observed in the inspected files.\n"
        "Do NOT mention 'No issues found'.\n\n"
        f"{joined}"
    )


def _strip_trailing_dismissals(text: str) -> str:
    lines = text.splitlines()
    kept: list[str] = []
    skip_next_dismissal = False
    for line in lines:
        low = line.strip().lower().rstrip(".!")
        if low.startswith("## improvement") or low.startswith("## recommendation"):
            skip_next_dismissal = True
            kept.append(line)
            continue
        if low in _BARE_DISMISSAL_SET:
            if skip_next_dismissal and kept and kept[-1].strip().startswith("##"):
                kept.pop()
            skip_next_dismissal = False
            continue
        skip_next_dismissal = False
        kept.append(line)
    return "\n".join(kept).strip()


def _normalize_slm_markdown(text: str) -> str:
    """Clean raw SLM diff prefixes or unclosed code fences before UI Markdown rendering."""
    cleaned = _strip_trailing_dismissals(text).strip()
    if not cleaned:
        return ""
    if cleaned.startswith("Fix (unified diff):"):
        body = cleaned[len("Fix (unified diff):") :].strip()
        if not body.startswith("```"):
            cleaned = f"```diff\n{body}\n```"
    elif cleaned.startswith("diff --git "):
        cleaned = f"```diff\n{cleaned}\n```"
    if cleaned.count("```") % 2 == 1:
        cleaned += "\n```"
    return cleaned


def _render_grounded_report(
    digest: ToolEvidenceDigest,
    slm_text: str,
    *,
    agent_name: str = "code_analyst",
) -> str:
    lines: list[str] = ["## Overview & Inspected Files", ""]
    if digest.repo_url:
        lines.append(f"- **Repository:** `{digest.repo_url}`")
    if digest.tools_run:
        lines.append(
            "- **Tools Executed:** " + ", ".join(f"`{t}`" for t in digest.tools_run)
        )
    if digest.files_analyzed is not None:
        ccn_part = f", avg CCN `{digest.average_ccn:.1f}`" if digest.average_ccn is not None else ""
        nloc_part = f", `{digest.total_nloc}` NLOC" if digest.total_nloc is not None else ""
        lines.append(
            f"- **Static Analysis Coverage:** `{digest.files_analyzed}` files analyzed{nloc_part}{ccn_part}"
        )
    if digest.files_read:
        lines.append(
            "- **Files Read:** " + ", ".join(f"`{p}`" for p in digest.files_read)
        )

    include_analysis_section = (
        agent_name in {"code_analyst", "devops_agent"}
        or bool(digest.findings)
        or digest.static_analysis_ran
        or digest.trivy_ran
        or bool(digest.tool_errors)
    )
    if include_analysis_section:
        lines.extend(["", "## Static Analysis & Security Findings", ""])
        if digest.findings:
            lines.extend(
                [
                    "| Severity | Scanner | File | Line | Rule / CWE | Finding |",
                    "| :--- | :--- | :--- | :--- | :--- | :--- |",
                ]
            )
            for item in digest.findings:
                rule_label = f"`{item['rule_id']}`"
                if item["cwe"]:
                    rule_label += f" ({item['cwe']})"
                msg = item["message"].replace("|", "\\|")[:180]
                lines.append(
                    f"| {item['severity']} | {item['tool']} | `{item['file']}` | {item['line']} | {rule_label} | {msg} |"
                )
        elif digest.static_analysis_ran or digest.trivy_ran:
            scanners = " + ".join(
                name
                for name, ran in (("Semgrep/Ruff", digest.static_analysis_ran), ("Trivy", digest.trivy_ran))
                if ran
            )
            lines.append(f"{scanners} completed with **0 findings** across the inspected files.")
        elif digest.tool_errors:
            lines.append("Some analysis tools failed during inspection:")
            for err in digest.tool_errors:
                lines.append(f"- `{err}`")
        else:
            lines.append("No static-analysis tool output was available; review is based on inspected files.")

    include_test_section = bool(digest.test_runs)
    if include_test_section:
        lines.extend(["", "## Test Execution Results", ""])
        for run in digest.test_runs:
            status_badge = str(run.get("status") or "unknown").upper()
            stack_label = f" | **Stack:** `{run['stack']}`" if run.get("stack") else ""
            cmd_label = f"`{run['command']}`" if run.get("command") else "default test command"
            exit_label = f" (exit `{run['exit_code']}`)" if run.get("exit_code") is not None else ""
            lines.append(
                f"- **{status_badge}** via `{run['tool']}`{stack_label}: {cmd_label}{exit_label}"
            )
            if run.get("excerpt"):
                lines.append("")
                for err_line in str(run["excerpt"]).splitlines():
                    cleaned_err = err_line.removeprefix("[ERROR]").strip()
                    if cleaned_err:
                        lines.append(f"  - `{cleaned_err[:220]}`")

    cleaned_slm = _normalize_slm_markdown(slm_text)
    slm_contradicts = any(p in cleaned_slm.lower() for p in _CONTRADICTION_PHRASES)
    if cleaned_slm and not is_bare_no_issues_reply(cleaned_slm) and not slm_contradicts:
        if digest.findings:
            section_title = "## Proposed Fixes & Recommendations"
        elif digest.test_runs:
            section_title = "## Root Cause & Proposed Fix"
        else:
            section_title = "## Architecture & File Summary"
        lines.extend(["", section_title, "", cleaned_slm])

    return "\n".join(lines)


async def finalize_reason_turn(
    *,
    agent_name: str,
    state: dict[str, Any],
    llm_client: LLMClientProtocol,
    history: list[dict[str, Any]],
    ai_message: AIMessage,
    provider: VCSProvider,
    max_tool_calls: int,
    allowed_tools: Sequence[str],
) -> AIMessage:
    """
    Validate a specialist's reasoning output:
      1. If it stopped with no/shallow tools on a repo task, dispatch deterministic read/analysis
         tool calls so LangGraph executes real tools instead of returning an ungrounded dismissal.
      2. If substantive tools already ran yet the model emitted a bare/contradictory 'No issues'
         dismissal, run one fix/summary-oriented SLM pass and combine it with verified findings.
    """
    recovery = maybe_recover_with_evidence(
        agent_name=agent_name,
        state=state,
        ai_message=ai_message,
        provider=provider,
        max_tool_calls=max_tool_calls,
        allowed_tools=allowed_tools,
    )
    if recovery is not None:
        _logger.info(
            "%s: evidence guard dispatched %d recovery tool call(s)",
            agent_name,
            len(recovery.tool_calls or ()),
        )
        return recovery

    messages: Sequence[BaseMessage] = state.get("messages") or ()
    reply_text = str(ai_message.content or "")
    if not ai_message.tool_calls:
        summary = collect_execution_summary(messages)
        digest = extract_tool_evidence_digest(messages)
        if not summary.substantive_ran and digest.tool_errors and is_bare_no_issues_reply(reply_text):
            _logger.info(
                "%s: replacing false clean dismissal with tool error report (%d errors)",
                agent_name,
                len(digest.tool_errors),
            )
            return AIMessage(content=_render_grounded_report(digest, "", agent_name=agent_name))

        if (
            summary.substantive_ran
            and not summary.has_block_or_auth
            and _is_false_clean_reply(reply_text, digest)
        ):
            _logger.info(
                "%s: synthesizing grounded report (findings=%d, files=%d)",
                agent_name,
                len(digest.findings),
                len(digest.files_read),
            )
            if digest.findings:
                followup_messages = [
                    {
                        "role": "system",
                        "content": (
                            "You are a senior DevSecOps engineer. Explain each risk briefly and "
                            "provide the exact code or configuration fix."
                        ),
                    },
                    {"role": "user", "content": _build_fix_prompt(digest)},
                ]
            elif digest.test_runs:
                followup_messages = [
                    {
                        "role": "system",
                        "content": (
                            "You are a senior debugging engineer. Diagnose why tests failed "
                            "from the tool output and inspected source files, and provide the exact fix."
                        ),
                    },
                    {"role": "user", "content": _build_test_debug_prompt(digest)},
                ]
            else:
                followup_messages = [
                    {
                        "role": "system",
                        "content": (
                            "You are a senior DevOps architect. Explain repository structure and "
                            "configurations clearly."
                        ),
                    },
                    {"role": "user", "content": _build_architecture_summary_prompt(digest)},
                ]

            with suppress_token_stream():
                resynth = await llm_client.chat(
                    messages=followup_messages, tools=None, temperature=0.0
                )
            resynth_text = str(resynth.content or "")
            if (
                digest.findings
                or digest.test_runs
                or digest.tools_run
                or is_bare_no_issues_reply(resynth_text)
                or _has_ungrounded_cwe_claims(resynth_text, digest)
                or _is_leaked_tool_call_text(resynth_text)
                or resynth_text.lstrip().lower().startswith("```suggestion")
                or _has_repetitive_loop(resynth_text)
            ):
                bad_resynth = (
                    _has_ungrounded_cwe_claims(resynth_text, digest)
                    or _is_leaked_tool_call_text(resynth_text)
                    or resynth_text.lstrip().lower().startswith("```suggestion")
                    or _has_repetitive_loop(resynth_text)
                )
                clean_resynth = "" if bad_resynth else resynth_text
                return AIMessage(
                    content=_render_grounded_report(digest, clean_resynth, agent_name=agent_name)
                )
            return resynth

    return ai_message
