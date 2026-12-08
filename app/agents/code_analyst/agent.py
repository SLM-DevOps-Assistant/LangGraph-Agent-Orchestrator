"""V1 Code Analyst Agent implemented as a self-contained LangGraph subgraph."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import END, StateGraph

from app.agents.base import AgentMetadata, BaseAgent
from app.agents.code_analyst.prompts import CODE_ANALYST_SYSTEM_PROMPT
from app.agents.code_analyst.tools import (
    CODE_ANALYST_ALLOWED_TOOLS,
    CODE_ANALYST_TOOLS,
)
from app.core.errors import ToolPermissionError
from app.core.logging import get_logger
from app.graph.state import OrchestratorState
from app.infrastructure.llm_client import LLMClientProtocol, serialize_messages_for_openai
from app.infrastructure.mcp_client import MCPClientProtocol

logger = get_logger("agents.code_analyst")


class CodeAnalystAgent(BaseAgent):
    """
    Specialist V1 agent dedicated to reviewing public GitHub repositories via the
    official GitHub MCP Server container (Streamable HTTP on port 8082).

    Internal Subgraph Topology:
        START -> analyst_reason -> (has tool calls?) -> analyst_tools -> analyst_reason
                                -> (no tool calls)   -> END
    """

    def __init__(
        self,
        llm_client: LLMClientProtocol,
        mcp_client: MCPClientProtocol,
        *,
        max_tool_calls: int = 10,
    ) -> None:
        self._llm_client = llm_client
        self._mcp_client = mcp_client
        self._max_tool_calls = max_tool_calls
        self._metadata = AgentMetadata(
            name="code_analyst",
            display_name="Code Analyst Agent (V1)",
            description=(
                "Reviews source code from public GitHub repositories for bugs, security risks, "
                "maintainability, and code quality, and returns a structured Markdown review."
            ),
            version="1.0.0",
            capabilities=(
                "public_github_repo_review",
                "static_code_quality_analysis",
                "bug_and_security_detection",
            ),
            allowed_tools=CODE_ANALYST_ALLOWED_TOOLS,
            routing_examples=(
                "Review the Python code in https://github.com/owner/repo",
                "Analyze code quality and potential bugs in https://github.com/org/project",
                "Audit this public GitHub repository for maintainability issues",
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
        """Call the SLM/LLM with conversation history and read-only GitHub MCP tools."""
        tool_calls_so_far = state.get("tool_call_count", 0)
        tools_available = (
            CODE_ANALYST_TOOLS if tool_calls_so_far < self._max_tool_calls else None
        )

        history = serialize_messages_for_openai(
            system_prompt=CODE_ANALYST_SYSTEM_PROMPT,
            messages=state["messages"],
        )

        logger.info(
            "code_analyst: reasoning | messages=%d | tool_calls_so_far=%d/%d",
            len(state["messages"]),
            tool_calls_so_far,
            self._max_tool_calls,
        )

        ai_message: AIMessage = await self._llm_client.chat(
            messages=history,
            tools=tools_available,
        )

        has_tool_calls = bool(ai_message.tool_calls)
        return {
            "messages": [ai_message],
            "final_response": None if has_tool_calls else (str(ai_message.content) or ""),
        }

    async def _tool_node(self, state: OrchestratorState) -> dict[str, Any]:
        """Execute read-only tool calls against the GitHub MCP Server container."""
        last_message = state["messages"][-1]
        tool_calls = getattr(last_message, "tool_calls", None) or []

        if not tool_calls:
            return {}

        current_count = state.get("tool_call_count", 0)
        allowed = set(self._metadata.allowed_tools)
        auth_token = state.get("metadata", {}).get("github_token")
        tool_messages: list[ToolMessage] = []

        for tc in tool_calls:
            tool_name = tc["name"]
            tool_args = tc.get("args", {})
            tool_call_id = tc["id"]

            if current_count >= self._max_tool_calls:
                logger.warning(
                    "code_analyst: max tool calls reached (%d/%d), blocking '%s'",
                    current_count,
                    self._max_tool_calls,
                    tool_name,
                )
                tool_messages.append(
                    ToolMessage(
                        content=(
                            "Tool call budget exhausted. Produce the best code review possible "
                            "with the files already inspected."
                        ),
                        tool_call_id=tool_call_id,
                    )
                )
                continue

            current_count += 1
            result_str = await self._safe_execute(
                tool_name=tool_name,
                tool_args=tool_args,
                allowed_tools=allowed,
                auth_token=auth_token,
            )
            tool_messages.append(
                ToolMessage(content=result_str, tool_call_id=tool_call_id)
            )

        return {
            "messages": tool_messages,
            "tool_call_count": current_count,
        }

    async def _safe_execute(
        self,
        *,
        tool_name: str,
        tool_args: dict[str, Any],
        allowed_tools: set[str],
        auth_token: str | None,
    ) -> str:
        """Execute a single read-only MCP tool call, returning model-readable errors on failure."""
        try:
            return await self._mcp_client.execute_tool(
                tool_name,
                tool_args,
                allowed_tools=allowed_tools,
                agent_name=self._metadata.name,
                auth_token=auth_token,
                readonly=True,
            )
        except ToolPermissionError as exc:
            logger.warning("Tool permission denied: %s", exc.message)
            return f"PermissionError: {exc.message}"
        except Exception as exc:
            logger.error("Tool '%s' failed: %s", tool_name, exc, exc_info=True)
            return f"ToolExecutionError ({tool_name}): {exc}"

    def _should_continue(self, state: OrchestratorState) -> str:
        """Route to tool execution if the latest AI message requested tools."""
        last_message = state["messages"][-1]
        if getattr(last_message, "tool_calls", None):
            return "analyst_tools"
        return "__end__"
