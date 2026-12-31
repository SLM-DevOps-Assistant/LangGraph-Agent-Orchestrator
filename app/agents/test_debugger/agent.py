"""Test Generation & Debugging Agent implemented as a self-contained LangGraph subgraph."""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import END, StateGraph

from app.agents.artifacts import (
    extract_github_url,
    extract_inline_artifacts,
    infer_language_from_filename,
)
from app.agents.base import AgentMetadata, BaseAgent
from app.agents.evidence_guard import finalize_reason_turn
from app.agents.project_context import append_project_context, inject_project_hint_into_messages
from app.agents.shared_tools import (
    GET_FILE_CONTENTS,
    GITLAB_CREATE_OR_UPDATE_FILE,
    GITLAB_PUSH_FILES,
    detect_vcs_provider,
    looks_like_private_repo_error,
    resolve_provider_token,
)
from app.agents.test_debugger.prompts import TEST_DEBUG_SYSTEM_PROMPT
from app.agents.test_debugger.tools import (
    CREATE_OR_UPDATE_FILE,
    CREATE_PULL_REQUEST,
    PUSH_FILES,
    TEST_DEBUG_ALLOWED_TOOLS,
    TEST_DEBUG_WRITE_TOOLS,
    get_test_debug_tools,
    is_allowed_code_or_test_path,
)
from app.core.errors import ToolPermissionError
from app.core.logging import get_logger
from app.graph.state import OrchestratorState
from app.infrastructure.llm_client import (
    FINAL_SYNTHESIS_DIRECTIVE,
    LLMClientProtocol,
    serialize_messages_for_openai,
)
from app.infrastructure.mcp_client import MCPClientProtocol
from app.infrastructure.streaming import get_stream_emitter, suppress_token_stream
from app.infrastructure.token_store import TokenStoreProtocol

logger = get_logger("agents.test_debugger")

_SHA_PATTERN = re.compile(r"SHA:\s*([0-9a-f]{40})", re.IGNORECASE)


class TestDebuggerAgent(BaseAgent):
    """
    Specialist agent for test execution & coverage measurement, failing-test root-cause
    debugging, unit/integration/regression test generation, sandbox self-verification,
    and human-in-the-loop branch + PR commits.
    """

    __test__ = False

    def __init__(
        self,
        llm_client: LLMClientProtocol,
        mcp_client: MCPClientProtocol,
        *,
        token_store: TokenStoreProtocol | None = None,
        max_tool_calls: int = 16,
    ) -> None:
        self._llm_client = llm_client
        self._mcp_client = mcp_client
        self._token_store = token_store
        # Ensure enough budget for inspect -> baseline -> verify -> retry -> optional commit
        self._max_tool_calls = max(max_tool_calls, 14)
        self._metadata = AgentMetadata(
            name="test_debug_agent",
            display_name="Test & Debug Agent",
            description=(
                "Runs existing tests and measures coverage, diagnoses failing tests and bugs, "
                "generates unit/integration/regression tests when needed, self-verifies all "
                "proposed tests and fixes in an isolated sandbox, and commits via PR on approval."
            ),
            version="1.0.0",
            capabilities=(
                "test_execution_and_coverage",
                "failing_test_root_cause_debugging",
                "unit_integration_regression_test_generation",
                "sandbox_patch_verification",
                "verified_pr_commit_on_demand",
            ),
            allowed_tools=TEST_DEBUG_ALLOWED_TOOLS,
            routing_examples=(
                "Debug the failing tests in https://github.com/owner/repo and propose a verified fix",
                "Generate missing unit tests to improve coverage on https://github.com/owner/repo",
                "Fix the failing test in https://github.com/owner/repo, add regression tests, and open a PR",
                "Write unit and edge-case tests for PR #1 on https://github.com/owner/repo",
            ),
        )

    @property
    def metadata(self) -> AgentMetadata:
        return self._metadata

    def build_subgraph(self) -> Any:
        """Compile the Test & Debug Agent's isolated reasoning + tool-execution subgraph."""
        builder = StateGraph(OrchestratorState)

        builder.add_node("td_reason", self._reason_node)
        builder.add_node("td_tools", self._tool_node)

        builder.set_entry_point("td_reason")
        builder.add_conditional_edges(
            "td_reason",
            self._should_continue,
            {
                "td_tools": "td_tools",
                "__end__": END,
            },
        )
        builder.add_edge("td_tools", "td_reason")

        return builder.compile()

    async def _reason_node(self, state: OrchestratorState) -> dict[str, Any]:
        """Call the SLM/LLM with conversation history and provider-scoped TestDebuggerAgent tools."""
        tool_calls_so_far = state.get("tool_call_count", 0)
        provider = detect_vcs_provider(state["messages"], metadata=state.get("metadata"))
        tools_available = (
            get_test_debug_tools(provider) if tool_calls_so_far < self._max_tool_calls else None
        )

        history = inject_project_hint_into_messages(
            serialize_messages_for_openai(
                system_prompt=append_project_context(
                    TEST_DEBUG_SYSTEM_PROMPT, state.get("metadata")
                ),
                messages=state["messages"],
            ),
            state.get("metadata"),
        )
        if tools_available is None:
            history.append({"role": "user", "content": FINAL_SYNTHESIS_DIRECTIVE})

        logger.info(
            "test_debug_agent: reasoning | messages=%d | tool_calls_so_far=%d/%d",
            len(state["messages"]),
            tool_calls_so_far,
            self._max_tool_calls,
        )

        with suppress_token_stream():
            ai_message: AIMessage = await self._llm_client.chat(
                messages=history,
                tools=tools_available,
            )
            ai_message = await finalize_reason_turn(
                agent_name=self._metadata.name,
                state=state,
                llm_client=self._llm_client,
                history=history,
                ai_message=ai_message,
                provider=provider,
                max_tool_calls=self._max_tool_calls,
                allowed_tools=self._metadata.allowed_tools,
            )

        if ai_message.tool_calls:
            return {"messages": [ai_message]}

        raw_content = str(ai_message.content) or ""
        clean_content, extracted_artifacts = extract_inline_artifacts(
            raw_content,
            default_filename="tests/test_generated.py",
            default_branch="test/add-tests-and-fixes",
        )
        emitter = get_stream_emitter()
        if emitter is not None and clean_content:
            emitter.emit_delta(clean_content)

        delta: dict[str, Any] = {
            "messages": [ai_message],
            "final_response": clean_content,
            "agent_outputs": [
                {
                    "agent": self._metadata.name,
                    "display_name": self._metadata.display_name,
                    "content": clean_content,
                }
            ],
        }
        if extracted_artifacts:
            delta["artifacts"] = extracted_artifacts
        return delta

    async def _resolve_user_token(self, state: OrchestratorState) -> tuple[str | None, bool]:
        provider = detect_vcs_provider(state["messages"], metadata=state.get("metadata"))
        return await resolve_provider_token(state, self._token_store, provider)

    async def _tool_node(self, state: OrchestratorState) -> dict[str, Any]:
        """Execute read, sandbox verification, or guarded GitHub write tool calls."""
        last_message = state["messages"][-1]
        tool_calls = getattr(last_message, "tool_calls", None) or []
        if not tool_calls:
            return {}

        current_count = state.get("tool_call_count", 0)
        allowed = set(self._metadata.allowed_tools)
        provider = detect_vcs_provider(state["messages"], metadata=state.get("metadata"))
        auth_token, user_has_oauth = await resolve_provider_token(
            state, self._token_store, provider
        )

        executable: list[tuple[int, dict[str, Any]]] = []
        results: list[ToolMessage | None] = [None] * len(tool_calls)

        for idx, tc in enumerate(tool_calls):
            if current_count >= self._max_tool_calls:
                results[idx] = ToolMessage(
                    content=(
                        "Tool call budget exhausted. Summarize your findings, verification results, "
                        "and verified files with the data collected so far."
                    ),
                    tool_call_id=tc["id"],
                )
            else:
                current_count += 1
                executable.append((idx, tc))

        auth_required = bool(state.get("auth_required", False))
        auth_provider = state.get("auth_provider")
        new_artifacts: list[dict[str, Any]] = []
        existing_artifacts = list(state.get("artifacts") or [])

        # Execute sequentially if any write or sandbox verification call is in the batch
        has_write = any(tc["name"] in TEST_DEBUG_WRITE_TOOLS for _, tc in executable)
        if executable:
            if has_write:
                outputs = []
                running_artifacts = list(existing_artifacts)
                for _, tc in executable:
                    res = await self._safe_execute(
                        tool_name=tc["name"],
                        tool_args=dict(tc.get("args") or {}),
                        allowed_tools=allowed,
                        auth_token=auth_token,
                        user_has_oauth=user_has_oauth,
                        existing_artifacts=running_artifacts,
                        provider=provider,
                    )
                    outputs.append(res)
                    if res[2]:
                        running_artifacts.extend(res[2])
            else:
                outputs = await asyncio.gather(
                    *(
                        self._safe_execute(
                            tool_name=tc["name"],
                            tool_args=dict(tc.get("args") or {}),
                            allowed_tools=allowed,
                            auth_token=auth_token,
                            user_has_oauth=user_has_oauth,
                            existing_artifacts=existing_artifacts,
                            provider=provider,
                        )
                        for _, tc in executable
                    )
                )

            for (idx, tc), (result_str, needs_auth, arts) in zip(executable, outputs, strict=True):
                if needs_auth:
                    auth_required = True
                    auth_provider = provider
                if arts:
                    new_artifacts.extend(arts)
                results[idx] = ToolMessage(content=result_str, tool_call_id=tc["id"])

        delta: dict[str, Any] = {
            "messages": [m for m in results if m is not None],
            "tool_call_count": current_count,
            "auth_required": auth_required,
            "auth_provider": auth_provider,
        }
        if new_artifacts:
            delta["artifacts"] = new_artifacts
        return delta

    async def _safe_execute(
        self,
        *,
        tool_name: str,
        tool_args: dict[str, Any],
        allowed_tools: set[str],
        auth_token: str | None,
        user_has_oauth: bool,
        existing_artifacts: list[dict[str, Any]],
        provider: str = "github",
    ) -> tuple[str, bool, list[dict[str, Any]]]:
        """Execute a tool call with OAuth + path safety guards."""
        provider_label = "GitLab" if provider == "gitlab" else "GitHub"
        if "raw_arguments" in tool_args and len(tool_args) == 1:
            return (
                f"ToolError ({tool_name}): Your tool call JSON arguments were truncated or invalid. "
                "Keep file contents concise and retry with valid JSON arguments.",
                False,
                [],
            )

        is_write = tool_name in TEST_DEBUG_WRITE_TOOLS

        if is_write:
            if not user_has_oauth or not auth_token:
                return (
                    f"[AUTH_REQUIRED]: Committing tests or fixes to {provider_label} requires the "
                    f"user's own {provider_label} OAuth account. Ask the user to click "
                    f"'Connect {provider_label}' and then confirm.",
                    True,
                    [],
                )

            if tool_name in {PUSH_FILES, GITLAB_PUSH_FILES}:
                files = tool_args.get("files")
                if not isinstance(files, list) or not files:
                    return ("ValidationError: `files` must be a non-empty list.", False, [])
                for item in files:
                    path = str((item or {}).get("path") or "").strip()
                    if not is_allowed_code_or_test_path(path):
                        return (
                            f"PermissionError: Refused protected or unsafe path '{path}'. "
                            "TestDebuggerAgent cannot modify `.github/workflows/`, `.env*`, "
                            "keys, or paths containing `..`.",
                            False,
                            [],
                        )
            elif tool_name in {CREATE_OR_UPDATE_FILE, GITLAB_CREATE_OR_UPDATE_FILE}:
                target_path = str(tool_args.get("path") or tool_args.get("file_path") or "").strip()
                if not is_allowed_code_or_test_path(target_path):
                    return (
                        f"PermissionError: Refused protected or unsafe path '{target_path}'.",
                        False,
                        [],
                    )
                if (
                    tool_name == CREATE_OR_UPDATE_FILE
                    and not tool_args.get("sha")
                    and tool_args.get("owner")
                    and tool_args.get("repo")
                ):
                    detected_sha = await self._lookup_existing_sha(
                        owner=str(tool_args["owner"]),
                        repo=str(tool_args["repo"]),
                        path=target_path,
                        branch=str(tool_args.get("branch") or "main"),
                        allowed_tools=allowed_tools,
                        auth_token=auth_token,
                    )
                    if detected_sha:
                        tool_args["sha"] = detected_sha

        try:
            output = await self._mcp_client.execute_tool(
                tool_name,
                tool_args,
                allowed_tools=allowed_tools,
                agent_name=self._metadata.name,
                auth_token=auth_token,
                readonly=not is_write,
            )

            artifacts: list[dict[str, Any]] = []
            if "error" not in output.lower()[:40]:
                artifacts = self._artifacts_from_write_tool(
                    tool_name=tool_name,
                    tool_args=tool_args,
                    output=output,
                    existing_artifacts=existing_artifacts,
                )

            if looks_like_private_repo_error(output, user_has_oauth=user_has_oauth):
                hint = (
                    f"\n\n[AUTH_REQUIRED]: This repository could not be accessed "
                    f"({'stored OAuth credentials were rejected (401)' if user_has_oauth else f'without user {provider_label} OAuth authorization (it may be private)'}). "
                    f"Click 'Connect {provider_label}' (or reconnect) to authorize {provider_label} access."
                )
                return f"{output}{hint}", True, artifacts

            return output, False, artifacts
        except ToolPermissionError as exc:
            logger.warning("Tool permission denied: %s", exc.message)
            return f"PermissionError: {exc.message}", False, []
        except Exception as exc:
            logger.error("Tool '%s' failed: %s", tool_name, exc, exc_info=True)
            err_text = f"ToolExecutionError ({tool_name}): {exc}"
            if looks_like_private_repo_error(err_text, user_has_oauth=user_has_oauth):
                return (
                    f"{err_text}\n[AUTH_REQUIRED]: User needs to connect {provider_label} OAuth "
                    f"to access private {provider_label} repositories.",
                    True,
                    [],
                )
            return err_text, False, []

    @staticmethod
    def _artifacts_from_write_tool(
        *,
        tool_name: str,
        tool_args: dict[str, Any],
        output: str,
        existing_artifacts: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Build committed UI artifact entries when a write tool succeeds."""
        owner = str(tool_args.get("owner") or "").strip() or None
        repo = str(tool_args.get("repo") or "").strip() or None

        if tool_name == PUSH_FILES:
            branch = str(tool_args.get("branch") or "main").strip()
            commit_url = extract_github_url(output)
            created: list[dict[str, Any]] = []
            for item in tool_args.get("files") or []:
                if not isinstance(item, dict):
                    continue
                path = str(item.get("path") or "").strip()
                content = str(item.get("content") or "")
                if not path:
                    continue
                art_id = f"{owner}/{repo}/{path}" if owner and repo else path
                created.append(
                    {
                        "id": art_id,
                        "filename": path,
                        "content": content,
                        "language": infer_language_from_filename(path),
                        "owner": owner,
                        "repo": repo,
                        "branch": branch,
                        "committed": True,
                        "commit_url": commit_url,
                    }
                )
            return created

        if tool_name == CREATE_OR_UPDATE_FILE:
            path = str(tool_args.get("path") or "").strip()
            if not path:
                return []
            branch = str(tool_args.get("branch") or "main").strip()
            art_id = f"{owner}/{repo}/{path}" if owner and repo else path
            return [
                {
                    "id": art_id,
                    "filename": path,
                    "content": str(tool_args.get("content") or ""),
                    "language": infer_language_from_filename(path),
                    "owner": owner,
                    "repo": repo,
                    "branch": branch,
                    "committed": True,
                    "commit_url": extract_github_url(output),
                }
            ]

        if tool_name == CREATE_PULL_REQUEST:
            pr_url = extract_github_url(output)
            head = str(tool_args.get("head") or "").strip()
            if not pr_url or not owner or not repo:
                return []
            # Attach the PR URL to every artifact committed on that repo/branch
            updates: list[dict[str, Any]] = []
            for art in existing_artifacts:
                if art.get("owner") == owner and art.get("repo") == repo:
                    updates.append(
                        {
                            "id": art["id"],
                            "filename": art["filename"],
                            "owner": owner,
                            "repo": repo,
                            "branch": head or art.get("branch") or "main",
                            "committed": True,
                            "pr_url": pr_url,
                        }
                    )
            return updates

        return []

    async def _lookup_existing_sha(
        self,
        *,
        owner: str,
        repo: str,
        path: str,
        branch: str,
        allowed_tools: set[str],
        auth_token: str,
    ) -> str | None:
        try:
            raw = await self._mcp_client.execute_tool(
                GET_FILE_CONTENTS,
                {"owner": owner, "repo": repo, "path": path, "ref": branch},
                allowed_tools=allowed_tools,
                agent_name=self._metadata.name,
                auth_token=auth_token,
                readonly=True,
            )
            match = _SHA_PATTERN.search(raw)
            if match:
                return match.group(1)
            data = json.loads(raw)
            if isinstance(data, dict) and isinstance(data.get("sha"), str):
                return data["sha"]
        except Exception:
            return None
        return None

    def _should_continue(self, state: OrchestratorState) -> str:
        last_message = state["messages"][-1]
        if getattr(last_message, "tool_calls", None):
            return "td_tools"
        return "__end__"
