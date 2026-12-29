"""Documentation Agent implemented as a self-contained LangGraph subgraph."""

from __future__ import annotations

import asyncio
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import END, StateGraph

from app.agents.base import AgentMetadata, BaseAgent
from app.agents.documentation.prompts import DOCUMENTATION_SYSTEM_PROMPT
from app.agents.documentation.tools import (
    DOCUMENTATION_ALLOWED_TOOLS,
    DOCUMENTATION_TOOLS,
)
from app.core.errors import ToolPermissionError
from app.core.logging import get_logger
from app.graph.state import OrchestratorState
from app.infrastructure.llm_client import LLMClientProtocol, serialize_messages_for_openai
from app.infrastructure.mcp_client import MCPClientProtocol
from app.infrastructure.token_store import TokenStoreProtocol

logger = get_logger("agents.documentation")

_AUTH_FAILURE_SIGNALS = (
    "401",
    "403",
    "404",
    "not found",
    "unauthorized",
    "bad credentials",
    "authentication failed",
    "repository not found",
)


class DocumentationAgent(BaseAgent):
    """
    Specialist agent for code & infrastructure explanation, README/docstring/API doc generation,
    and PR documentation-drift detection.

    Internal Subgraph Topology:
        START -> doc_reason -> (has tool calls?) -> doc_tools -> doc_reason
                            -> (no tool calls)   -> END
    """

    def __init__(
        self,
        llm_client: LLMClientProtocol,
        mcp_client: MCPClientProtocol,
        *,
        token_store: TokenStoreProtocol | None = None,
        max_tool_calls: int = 10,
    ) -> None:
        self._llm_client = llm_client
        self._mcp_client = mcp_client
        self._token_store = token_store
        self._max_tool_calls = max_tool_calls
        self._metadata = AgentMetadata(
            name="documentation_agent",
            display_name="Documentation Agent",
            description=(
                "Explains complex code and infrastructure configs in plain English, generates or "
                "updates README.md, inline docstrings, and API documentation, and flags outdated "
                "documentation during Pull Request reviews."
            ),
            version="1.0.0",
            capabilities=(
                "code_and_infra_explanation",
                "readme_and_api_doc_generation",
                "inline_docstring_generation",
                "pr_outdated_docs_detection",
            ),
            allowed_tools=DOCUMENTATION_ALLOWED_TOOLS,
            routing_examples=(
                "Explain how the Docker Compose and infra setup works in https://github.com/owner/repo",
                "Generate a README.md and API documentation for https://github.com/owner/repo",
                "Write inline docstrings for src/app.py in https://github.com/owner/repo",
                "Check PR #1 on https://github.com/owner/repo and flag any outdated docs",
            ),
        )

    @property
    def metadata(self) -> AgentMetadata:
        return self._metadata

    def build_subgraph(self) -> Any:
        """Compile the Documentation Agent's isolated reasoning + tool-execution subgraph."""
        builder = StateGraph(OrchestratorState)

        builder.add_node("doc_reason", self._reason_node)
        builder.add_node("doc_tools", self._tool_node)

        builder.set_entry_point("doc_reason")
        builder.add_conditional_edges(
            "doc_reason",
            self._should_continue,
            {
                "doc_tools": "doc_tools",
                "__end__": END,
            },
        )
        builder.add_edge("doc_tools", "doc_reason")

        return builder.compile()

    async def _reason_node(self, state: OrchestratorState) -> dict[str, Any]:
        """Call the SLM/LLM with conversation history and read-only GitHub/PR doc tools."""
        tool_calls_so_far = state.get("tool_call_count", 0)
        tools_available = (
            DOCUMENTATION_TOOLS if tool_calls_so_far < self._max_tool_calls else None
        )

        history = serialize_messages_for_openai(
            system_prompt=DOCUMENTATION_SYSTEM_PROMPT,
            messages=state["messages"],
        )

        logger.info(
            "documentation_agent: reasoning | messages=%d | tool_calls_so_far=%d/%d",
            len(state["messages"]),
            tool_calls_so_far,
            self._max_tool_calls,
        )

        ai_message: AIMessage = await self._llm_client.chat(
            messages=history,
            tools=tools_available,
        )

        has_tool_calls = bool(ai_message.tool_calls)
        if has_tool_calls:
            return {"messages": [ai_message]}

        content = str(ai_message.content) or ""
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
        metadata = state.get("metadata") or {}
        explicit_token = metadata.get("github_token")
        if isinstance(explicit_token, str) and explicit_token.strip():
            return explicit_token.strip(), True

        user_id = metadata.get("user_id")
        if user_id and self._token_store is not None:
            record = await self._token_store.get_token(str(user_id))
            if record is not None:
                return record.access_token, True

        return None, False

    async def _tool_node(self, state: OrchestratorState) -> dict[str, Any]:
        """Execute read-only GitHub/PR tool calls concurrently within the call budget."""
        last_message = state["messages"][-1]
        tool_calls = getattr(last_message, "tool_calls", None) or []

        if not tool_calls:
            return {}

        current_count = state.get("tool_call_count", 0)
        allowed = set(self._metadata.allowed_tools)
        auth_token, user_has_oauth = await self._resolve_user_token(state)

        executable: list[tuple[int, dict[str, Any]]] = []
        results: list[ToolMessage | None] = [None] * len(tool_calls)

        for idx, tc in enumerate(tool_calls):
            if current_count >= self._max_tool_calls:
                results[idx] = ToolMessage(
                    content=(
                        "Tool call budget exhausted. Produce the best documentation or doc-drift "
                        "report possible with the files already inspected."
                    ),
                    tool_call_id=tc["id"],
                )
            else:
                current_count += 1
                executable.append((idx, tc))

        auth_required = bool(state.get("auth_required", False))

        if executable:
            outputs = await asyncio.gather(
                *(
                    self._safe_execute(
                        tool_name=tc["name"],
                        tool_args=tc.get("args", {}),
                        allowed_tools=allowed,
                        auth_token=auth_token,
                        user_has_oauth=user_has_oauth,
                    )
                    for _, tc in executable
                )
            )
            for (idx, tc), (result_str, needs_auth) in zip(executable, outputs, strict=True):
                if needs_auth:
                    auth_required = True
                results[idx] = ToolMessage(content=result_str, tool_call_id=tc["id"])

        return {
            "messages": [m for m in results if m is not None],
            "tool_call_count": current_count,
            "auth_required": auth_required,
        }

    async def _safe_execute(
        self,
        *,
        tool_name: str,
        tool_args: dict[str, Any],
        allowed_tools: set[str],
        auth_token: str | None,
        user_has_oauth: bool,
    ) -> tuple[str, bool]:
        try:
            output = await self._mcp_client.execute_tool(
                tool_name,
                tool_args,
                allowed_tools=allowed_tools,
                agent_name=self._metadata.name,
                auth_token=auth_token,
                readonly=True,
            )
            if not user_has_oauth and self._looks_like_private_repo_error(output):
                hint = (
                    "\n\n[AUTH_REQUIRED]: This repository could not be accessed without user "
                    "GitHub OAuth authorization (it may be private). Inform the user they can "
                    "click the 'Connect GitHub' button to authorize private repository access."
                )
                return f"{output}{hint}", True
            return output, False
        except ToolPermissionError as exc:
            logger.warning("Tool permission denied: %s", exc.message)
            return f"PermissionError: {exc.message}", False
        except Exception as exc:
            logger.error("Tool '%s' failed: %s", tool_name, exc, exc_info=True)
            err_text = f"ToolExecutionError ({tool_name}): {exc}"
            if not user_has_oauth and self._looks_like_private_repo_error(err_text):
                return (
                    f"{err_text}\n[AUTH_REQUIRED]: User needs to connect GitHub OAuth to access "
                    "private repositories.",
                    True,
                )
            return err_text, False

    @staticmethod
    def _looks_like_private_repo_error(text: str) -> bool:
        lower = text.lower()
        if "error" not in lower and "not found" not in lower and "unauthorized" not in lower:
            return False
        return any(signal in lower for signal in _AUTH_FAILURE_SIGNALS)

    def _should_continue(self, state: OrchestratorState) -> str:
        last_message = state["messages"][-1]
        if getattr(last_message, "tool_calls", None):
            return "doc_tools"
        return "__end__"
