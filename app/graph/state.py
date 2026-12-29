"""Shared LangGraph state definition for the orchestrator and specialist agents."""

from __future__ import annotations

from typing import Annotated, Any

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class OrchestratorState(TypedDict):
    """
    Canonical state passed between the Supervisor Router and Specialist Agents.

    - messages: Full conversation history merged via `add_messages` (deduplicated by message ID).
    - target_agent: Optional caller-specified agent override.
    - selected_agent: Name of the agent selected by the Supervisor Router (or 'fallback').
    - routing_reason: Short justification for the routing decision.
    - tool_call_count: Number of MCP tool invocations executed during the current request.
    - final_response: Final text/Markdown answer returned to the frontend.
    - auth_required: True if an unauthenticated user attempted to access a private repository.
    - metadata: Extensible non-secret request context (e.g., user_id, UI preferences).
    """

    messages: Annotated[list[BaseMessage], add_messages]
    target_agent: str | None
    selected_agent: str | None
    routing_reason: str | None
    tool_call_count: int
    final_response: str | None
    auth_required: bool
    metadata: dict[str, Any]
