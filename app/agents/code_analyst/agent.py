"""Code Analyst Agent implemented as a self-contained LangGraph subgraph."""

from __future__ import annotations

import asyncio
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import END, StateGraph

from app.agents.base import AgentMetadata, BaseAgent
from app.agents.code_analyst.prompts import CODE_ANALYST_SYSTEM_PROMPT
from app.agents.code_analyst.tools import (
    CODE_ANALYST_ALLOWED_TOOLS,
    get_code_analyst_tools,
)
from app.agents.evidence_guard import finalize_reason_turn
from app.agents.project_context import append_project_context, inject_project_hint_into_messages
from app.agents.shared_tools import (
    detect_vcs_provider,
    looks_like_private_repo_error,
    resolve_provider_token,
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

logger = get_logger("agents.code_analyst")


class CodeAnalystAgent(BaseAgent):
    """
    Specialist agent dedicated to reviewing GitHub repositories (public and OAuth-authorized
    private repos) using GitHub MCP + Sandbox MCP tools.

    Internal Subgraph Topology:
        START -> analyst_reason -> (has tool calls?) -> analyst_tools -> analyst_reason
                                -> (no tool calls)   -> END
    """

    def __init__(
        self,
        llm_client: LLMClientProtocol,
        mcp_client: MCPClientProtocol,
        *,
        token_store: TokenStoreProtocol | None = None,
        max_tool_calls: int = 12,
    ) -> None:
        self._llm_client = llm_client
        self._mcp_client = mcp_client
        self._token_store = token_store
        self._max_tool_calls = max_tool_calls
        self._metadata = AgentMetadata(
            name="code_analyst",
            display_name="Code Analyst Agent",
            description=(
                "Reviews GitHub repositories and Pull Request diffs (public or OAuth-connected "
                "private repos) for bugs, security risks, maintainability, static analysis "
                "findings, test results, and GitHub Actions CI/CD diagnostics."
            ),
            version="2.1.0",
            capabilities=(
                "github_repo_review",
                "pull_request_code_review",
                "private_repo_oauth_access",
                "static_code_quality_analysis",
                "multi_language_test_execution",
                "github_actions_ci_diagnosis",
            ),
            allowed_tools=CODE_ANALYST_ALLOWED_TOOLS,
            routing_examples=(
                "Review the code in https://github.com/owner/repo",
                "Review PR #1 on https://github.com/owner/repo for bugs and security issues",
                "Run static analysis and tests on https://github.com/org/project",
                "Why did the latest GitHub Actions CI run fail on https://github.com/owner/repo?",
            ),
        )

    @property
    def metadata(self) -> AgentMetadata:
        return self._metadata

    def build_subgraph(self) -> Any:
        """Compile the Code Analyst's isolated reasoning + tool-execution subgraph."""
        builder = StateGraph(OrchestratorState)

        builder.add_node("analyst_reason", self._reason_node)
        builder.add_node("analyst_tools", self._tool_node)

        builder.set_entry_point("analyst_reason")
        builder.add_conditional_edges(
            "analyst_reason",
            self._should_continue,
            {
                "analyst_tools": "analyst_tools",
                "__end__": END,
            },
        )
        builder.add_edge("analyst_tools", "analyst_reason")

        return builder.compile()

    async def _reason_node(self, state: OrchestratorState) -> dict[str, Any]:
        """Call the SLM/LLM with conversation history and provider-scoped Code Analyst tools."""
        tool_calls_so_far = state.get("tool_call_count", 0)
        provider = detect_vcs_provider(state["messages"], metadata=state.get("metadata"))
        tools_available = (
            get_code_analyst_tools(provider) if tool_calls_so_far < self._max_tool_calls else None
        )

        history = inject_project_hint_into_messages(
            serialize_messages_for_openai(
                system_prompt=append_project_context(
                    CODE_ANALYST_SYSTEM_PROMPT, state.get("metadata")
                ),
                messages=state["messages"],
            ),
            state.get("metadata"),
        )
        if tools_available is None:
            history.append({"role": "user", "content": FINAL_SYNTHESIS_DIRECTIVE})

        logger.info(
            "code_analyst: reasoning | messages=%d | tool_calls_so_far=%d/%d",
            len(state["messages"]),
            tool_calls_so_far,
            self._max_tool_calls,
        )

        if tools_available is not None:
            # Suppress raw intermediate tokens (e.g. ```suggestion\nNo issues found.```)
            # before evidence verification runs; emit the verified final response cleanly below.
            with suppress_token_stream():
                ai_message: AIMessage = await self._llm_client.chat(
                    messages=history,
                    tools=tools_available,
                )
        else:
            ai_message = await self._llm_client.chat(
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

        has_tool_calls = bool(ai_message.tool_calls)
        if has_tool_calls:
            return {"messages": [ai_message]}

        content = str(ai_message.content) or ""
        if tools_available is not None:
            emitter = get_stream_emitter()
            if emitter is not None and content:
                emitter.emit_delta(content)
        return {
            "messages": [ai_message],
            "final_response": content,
            "agent_outputs": [
                {
                    "agent": self._metadata.name,
                    "display_name": self._metadata.display_name,
                    "content": content,
                }
            ],
        }

    async def _resolve_user_token(self, state: OrchestratorState) -> tuple[str | None, bool]:
        """Resolve per-user OAuth token for the active VCS provider (GitHub or GitLab)."""
        provider = detect_vcs_provider(state["messages"], metadata=state.get("metadata"))
        return await resolve_provider_token(state, self._token_store, provider)

    async def _tool_node(self, state: OrchestratorState) -> dict[str, Any]:
        """Execute read-only/analysis tool calls concurrently within the per-run call budget."""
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
                logger.warning(
                    "code_analyst: max tool calls reached (%d/%d), blocking '%s'",
                    current_count,
                    self._max_tool_calls,
                    tc["name"],
                )
                results[idx] = ToolMessage(
                    content=(
                        "Tool call budget exhausted. Produce the best code review possible "
                        "with the information already collected."
                    ),
                    tool_call_id=tc["id"],
                )
            else:
                current_count += 1
                executable.append((idx, tc))

        auth_required = bool(state.get("auth_required", False))
        auth_provider = state.get("auth_provider")

        if executable:
            outputs = await asyncio.gather(
                *(
                    self._safe_execute(
                        tool_name=tc["name"],
                        tool_args=tc.get("args", {}),
                        allowed_tools=allowed,
                        auth_token=auth_token,
                        user_has_oauth=user_has_oauth,
                        provider=provider,
                    )
                    for _, tc in executable
                )
            )
            for (idx, tc), (result_str, needs_auth) in zip(executable, outputs, strict=True):
                if needs_auth:
                    auth_required = True
                    auth_provider = provider
                results[idx] = ToolMessage(content=result_str, tool_call_id=tc["id"])

        return {
            "messages": [m for m in results if m is not None],
            "tool_call_count": current_count,
            "auth_required": auth_required,
            "auth_provider": auth_provider,
        }

    async def _safe_execute(
        self,
        *,
        tool_name: str,
        tool_args: dict[str, Any],
        allowed_tools: set[str],
        auth_token: str | None,
        user_has_oauth: bool,
        provider: str = "github",
    ) -> tuple[str, bool]:
        """Execute a single tool call, returning `(output, auth_required)`."""
        provider_label = "GitLab" if provider == "gitlab" else "GitHub"
        try:
            output = await self._mcp_client.execute_tool(
                tool_name,
                tool_args,
                allowed_tools=allowed_tools,
                agent_name=self._metadata.name,
                auth_token=auth_token,
                readonly=True,
            )
            if looks_like_private_repo_error(output, user_has_oauth=user_has_oauth):
                hint = (
                    f"\n\n[AUTH_REQUIRED]: This repository could not be accessed "
                    f"({'stored OAuth credentials were rejected (401)' if user_has_oauth else f'without user {provider_label} OAuth authorization (it may be private)'}). "
                    f"Click 'Connect {provider_label}' (or reconnect) to authorize {provider_label} access."
                )
                return f"{output}{hint}", True
            return output, False
        except ToolPermissionError as exc:
            logger.warning("Tool permission denied: %s", exc.message)
            return f"PermissionError: {exc.message}", False
        except Exception as exc:
            logger.error("Tool '%s' failed: %s", tool_name, exc, exc_info=True)
            err_text = f"ToolExecutionError ({tool_name}): {exc}"
            if looks_like_private_repo_error(err_text, user_has_oauth=user_has_oauth):
                return (
                    f"{err_text}\n[AUTH_REQUIRED]: User needs to connect {provider_label} OAuth "
                    f"to access private {provider_label} repositories.",
                    True,
                )
            return err_text, False

    def _should_continue(self, state: OrchestratorState) -> str:
        """Route to tool execution if the latest AI message requested tools."""
        last_message = state["messages"][-1]
        if getattr(last_message, "tool_calls", None):
            return "analyst_tools"
        return "__end__"
