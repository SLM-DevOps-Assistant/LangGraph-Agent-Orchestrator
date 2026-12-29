"""Shared LangGraph state definition for the orchestrator and specialist agents."""

from __future__ import annotations

from typing import Annotated, Any

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


def _merge_outputs(
    left: list[dict[str, Any]] | None,
    right: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """
    Reducer merging per-agent outputs idempotently across LangGraph subgraph boundaries.
    An explicit empty list `[]` resets outputs at the start of a new turn.
    """
    if right is None:
        return list(left or [])
    if len(right) == 0:
        return []
    merged: dict[str, dict[str, Any]] = {}
    for item in [*(left or []), *right]:
        key = str(item.get("agent", len(merged)))
        merged[key] = item
    return list(merged.values())


class OrchestratorState(TypedDict):
    """
    Canonical state passed between the Supervisor Router and Specialist Agents.

    - messages: Full conversation history merged via `add_messages` (deduplicated by message ID).
    - target_agent: Optional caller-specified agent override.
    - selected_agent: Name(s) of the agent(s) selected by the Supervisor Router (or 'fallback').
    - agent_plan: Ordered list of specialist agents scheduled for this turn (supports handoffs).
    - agent_step: Zero-based index of the current agent executing in `agent_plan`.
    - agent_outputs: Collected responses from each agent that ran during this turn.
    - routing_reason: Short justification for the routing decision.
    - tool_call_count: Number of MCP tool invocations executed during the current request.
    - final_response: Final text/Markdown answer returned to the frontend.
    - auth_required: True if an unauthenticated user attempted to access a private repository.
    - metadata: Extensible non-secret request context (e.g., user_id, UI preferences).
    """

    messages: Annotated[list[BaseMessage], add_messages]
    target_agent: str | None
    selected_agent: str | None
    agent_plan: list[str]
    agent_step: int
    agent_outputs: Annotated[list[dict[str, Any]], _merge_outputs]
    routing_reason: str | None
    tool_call_count: int
    final_response: str | None
    auth_required: bool
    metadata: dict[str, Any]
