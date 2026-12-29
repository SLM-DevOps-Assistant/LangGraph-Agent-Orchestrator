"""Top-level LangGraph orchestrator builder with single-agent and multi-agent handoff support.

Dynamically wires the Supervisor Router, all registered specialist agents from
`AgentRegistry`, a sequential handoff dispatcher, a response finalizer, and the Fallback node.
"""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, StateGraph

from app.agents.registry import AgentRegistry
from app.core.logging import get_logger
from app.graph.fallback_node import create_fallback_node
from app.graph.router_node import (
    FALLBACK_ROUTE,
    create_supervisor_router_node,
    route_to_first_agent,
)
from app.graph.state import OrchestratorState
from app.infrastructure.llm_client import LLMClientProtocol

logger = get_logger("graph.builder")

_ADVANCE_NODE = "advance_plan"
_FINALIZE_NODE = "finalize_response"


async def _advance_plan_node(state: OrchestratorState) -> dict[str, Any]:
    """Increment the execution step pointer after a specialist agent completes."""
    return {"agent_step": state.get("agent_step", 0) + 1}


def _route_after_advance(state: OrchestratorState) -> str:
    """
    Hand off to the next scheduled agent in `agent_plan`, or stop early if
    `auth_required` was flagged (private repo without OAuth) or the plan is finished.
    """
    if state.get("auth_required"):
        return _FINALIZE_NODE

    plan = state.get("agent_plan") or []
    step = state.get("agent_step", 0)
    if step < len(plan):
        next_agent = plan[step]
        logger.info("Multi-agent handoff -> %s (step %d/%d)", next_agent, step + 1, len(plan))
        return next_agent
    return _FINALIZE_NODE


async def _finalize_response_node(state: OrchestratorState) -> dict[str, Any]:
    """
    Combine outputs when multiple specialist agents collaborated in one turn;
    for single-agent runs, preserve the agent's response untouched.
    """
    outputs = state.get("agent_outputs") or []
    if len(outputs) <= 1:
        if outputs and not state.get("final_response"):
            return {"final_response": outputs[0]["content"]}
        return {}

    sections = [
        f"## {item['display_name']}\n\n{item['content'].strip()}"
        for item in outputs
        if item.get("content")
    ]
    combined = "\n\n---\n\n".join(sections)
    executed_agents = ",".join(item["agent"] for item in outputs)
    return {
        "selected_agent": executed_agents,
        "final_response": combined,
    }


def build_orchestrator_graph(
    registry: AgentRegistry,
    llm_client: LLMClientProtocol,
    checkpointer: BaseCheckpointSaver | None = None,
) -> Any:
    """
    Assemble and compile the top-level Agent Orchestrator LangGraph.

    Topology:
        START -> supervisor_router
                    ├── <agent_1> -> advance_plan -> (<agent_2> | finalize_response -> END)
                    ├── <agent_2> -> advance_plan -> (finalize_response -> END)
                    └── fallback  -> END
    """
    builder = StateGraph(OrchestratorState)

    # 1. Core gateway nodes
    builder.add_node("supervisor_router", create_supervisor_router_node(registry, llm_client))
    builder.add_node(FALLBACK_ROUTE, create_fallback_node(registry))
    builder.add_node(_ADVANCE_NODE, _advance_plan_node)
    builder.add_node(_FINALIZE_NODE, _finalize_response_node)

    # 2. Dynamically register every specialist agent's compiled subgraph
    supervisor_routes: dict[str, str] = {FALLBACK_ROUTE: FALLBACK_ROUTE}
    handoff_routes: dict[str, str] = {_FINALIZE_NODE: _FINALIZE_NODE}

    for agent in registry.list_agents():
        agent_name = agent.metadata.name
        builder.add_node(agent_name, agent.build_subgraph())
        builder.add_edge(agent_name, _ADVANCE_NODE)
        supervisor_routes[agent_name] = agent_name
        handoff_routes[agent_name] = agent_name

    # 3. Connect entry point, supervisor routing, sequential handoff, and exits
    builder.set_entry_point("supervisor_router")
    builder.add_conditional_edges(
        "supervisor_router",
        route_to_first_agent,
        supervisor_routes,
    )
    builder.add_conditional_edges(
        _ADVANCE_NODE,
        _route_after_advance,
        handoff_routes,
    )
    builder.add_edge(_FINALIZE_NODE, END)
    builder.add_edge(FALLBACK_ROUTE, END)

    compiled = builder.compile(checkpointer=checkpointer)
    logger.info(
        "Orchestrator LangGraph compiled | agents=%s",
        registry.list_names(),
    )
    return compiled
