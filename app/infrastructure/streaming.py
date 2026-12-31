"""Context-scoped SSE event emitter for live token and tool-status streaming."""

from __future__ import annotations

import asyncio
import contextvars
import json
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

_CURRENT_EMITTER: contextvars.ContextVar[StreamEmitter | None] = contextvars.ContextVar(
    "current_stream_emitter",
    default=None,
)

_TOOL_LABELS: dict[str, str] = {
    "get_repository_tree": "Inspecting repository structure",
    "get_file_contents": "Reading repository file",
    "search_code": "Searching codebase",
    "get_commit": "Inspecting commit details",
    "list_pull_requests": "Listing pull requests",
    "pull_request_read": "Inspecting pull request diff",
    "list_issues": "Listing GitHub issues",
    "issue_read": "Reading GitHub issue",
    "actions_list": "Checking GitHub Actions runs",
    "actions_get": "Inspecting workflow run",
    "get_job_logs": "Reading CI job logs",
    "run_static_analysis": "Running static analysis (Semgrep, Lizard, Ruff)",
    "run_repository_tests": "Running test suite & coverage in sandbox",
    "verify_patch_and_tests": "Verifying proposed tests & fixes in sandbox",
    "validate_devops_configs": "Validating Docker/CI/IaC configs in sandbox",
    "dockerhub_search_images": "Searching public Docker Hub images",
    "dockerhub_get_repository": "Checking Docker Hub repository",
    "dockerhub_list_tags": "Fetching Docker Hub image tags",
    "gitlab_get_repository_tree": "Inspecting GitLab repository structure",
    "gitlab_get_file_contents": "Reading GitLab file",
    "gitlab_search_code": "Searching GitLab codebase",
    "gitlab_list_merge_requests": "Listing GitLab merge requests",
    "gitlab_get_merge_request": "Inspecting GitLab merge request",
    "gitlab_list_issues": "Listing GitLab issues",
    "gitlab_get_issue": "Reading GitLab issue",
    "gitlab_list_pipelines": "Checking GitLab CI pipelines",
    "gitlab_list_pipeline_jobs": "Inspecting GitLab pipeline jobs",
    "gitlab_get_job_log": "Reading GitLab CI job logs",
    "create_branch": "Creating branch",
    "push_files": "Committing files",
    "create_or_update_file": "Committing file",
    "create_pull_request": "Opening pull request",
    "gitlab_create_branch": "Creating GitLab branch",
    "gitlab_push_files": "Committing files to GitLab",
    "gitlab_create_or_update_file": "Committing file to GitLab",
    "gitlab_create_merge_request": "Opening GitLab merge request",
}


def humanize_tool_status(tool_name: str) -> str:
    """Return a clean human-readable status message for a tool invocation."""
    return _TOOL_LABELS.get(tool_name, f"Running {tool_name.replace('_', ' ')}")


class StreamEmitter:
    """Async queue carrying structured SSE events for a single streaming request."""

    def __init__(self) -> None:
        self.queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self.suppress_tokens: bool = False

    def emit(self, event: str, data: dict[str, Any]) -> None:
        self.queue.put_nowait({"event": event, "data": data})

    def emit_status(self, message: str, *, stage: str = "working", **extra: Any) -> None:
        self.emit("status", {"stage": stage, "message": message, **extra})

    def emit_delta(self, content: str) -> None:
        if content and not self.suppress_tokens:
            self.emit("delta", {"content": content})

    def close(self) -> None:
        self.queue.put_nowait(None)


def get_stream_emitter() -> StreamEmitter | None:
    return _CURRENT_EMITTER.get()


@contextmanager
def bind_stream_emitter(emitter: StreamEmitter) -> Iterator[StreamEmitter]:
    token = _CURRENT_EMITTER.set(emitter)
    try:
        yield emitter
    finally:
        _CURRENT_EMITTER.reset(token)


@contextmanager
def suppress_token_stream() -> Iterator[None]:
    """Temporarily mute token deltas (e.g., during internal JSON supervisor routing)."""
    emitter = _CURRENT_EMITTER.get()
    if emitter is None:
        yield
        return
    prev = emitter.suppress_tokens
    emitter.suppress_tokens = True
    try:
        yield
    finally:
        emitter.suppress_tokens = prev


def format_sse(event: str, data: dict[str, Any]) -> str:
    """Serialize an event/payload pair into standard Server-Sent Events wire format."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
