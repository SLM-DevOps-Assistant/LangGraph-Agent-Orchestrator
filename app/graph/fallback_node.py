"""Fallback node handling requests that do not match any registered agent."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.messages import AIMessage

from app.agents.registry import AgentRegistry
from app.graph.state import OrchestratorState


def create_fallback_node(
    registry: AgentRegistry,
) -> Callable[[OrchestratorState], Awaitable[dict[str, Any]]]:
    """Return a node that gracefully informs the user of available specialist agents."""

    async def fallback_node(state: OrchestratorState) -> dict[str, Any]:
        agents_meta = registry.list_metadata()
        if agents_meta:
            catalog_lines = "\n".join(
                f"- **{meta.display_name}** (`{meta.name}`): {meta.description}"
                for meta in agents_meta
            )
            message = (
                "I could not match your request to an active specialist agent.\n\n"
                "### Currently Available Agents\n"
                f"{catalog_lines}\n\n"
                "Please rephrase your request for one of the capabilities above "
                "(for example, share a public GitHub repository URL to request a code review)."
            )
        else:
            message = "No specialist agents are currently registered in the orchestrator."

        return {
            "messages": [AIMessage(content=message)],
            "final_response": message,
        }

    return fallback_node
