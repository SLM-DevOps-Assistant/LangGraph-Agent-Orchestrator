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


def _merge_artifacts(
    left: list[dict[str, Any]] | None,
    right: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """
    Reducer merging document artifacts idempotently by `id` across subgraph boundaries.
    An explicit empty list `[]` resets artifacts at the start of a new turn.
    """
    if right is None:
        return list(left or [])
    if len(right) == 0:
        return []
    merged: dict[str, dict[str, Any]] = {}
    for item in [*(left or []), *right]:
        key = str(item.get("id") or item.get("filename") or len(merged))
        prev = merged.get(key, {})
        # Preserve earlier non-empty fields (e.g., content) while applying updates (e.g., pr_url)
        updated = {**prev, **{k: v for k, v in item.items() if v is not None}}
        merged[key] = updated
    return list(merged.values())


class OrchestratorState(TypedDict):
    """
    Canonical state passed between the Supervisor Router and Specialist Agents.
    """

    messages: Annotated[list[BaseMessage], add_messages]
    target_agent: str | None
    selected_agent: str | None
    agent_plan: list[str]
    agent_step: int
    agent_outputs: Annotated[list[dict[str, Any]], _merge_outputs]
    artifacts: Annotated[list[dict[str, Any]], _merge_artifacts]
    routing_reason: str | None
    tool_call_count: int
    final_response: str | None
    auth_required: bool
    auth_provider: str | None
    metadata: dict[str, Any]
