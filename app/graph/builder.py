"""Top-level LangGraph orchestrator builder.

Dynamically wires the Supervisor Router, all registered specialist agents from
`AgentRegistry`, and the Fallback node into a single compiled StateGraph.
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
    route_to_selected_agent,
)
from app.graph.state import OrchestratorState
from app.infrastructure.llm_client import LLMClientProtocol

logger = get_logger("graph.builder")


def build_orchestrator_graph(
    registry: AgentRegistry,
    llm_client: LLMClientProtocol,
    checkpointer: BaseCheckpointSaver | None = None,
) -> Any:
    """
    Assemble and compile the top-level Agent Orchestrator LangGraph.

    Topology:
        START -> supervisor_router
                    ├── <agent_1_subgraph> -> END
                    ├── <agent_2_subgraph> -> END   (automatically wired from registry)
                    └── fallback           -> END
    """
    builder = StateGraph(OrchestratorState)

    # 1. Supervisor Router & Fallback nodes
    builder.add_node("supervisor_router", create_supervisor_router_node(registry, llm_client))
    builder.add_node(FALLBACK_ROUTE, create_fallback_node(registry))

    # 2. Dynamically register every specialist agent's compiled subgraph
    route_map: dict[str, str] = {FALLBACK_ROUTE: FALLBACK_ROUTE}
    for agent in registry.list_agents():
        agent_name = agent.metadata.name
        builder.add_node(agent_name, agent.build_subgraph())
        builder.add_edge(agent_name, END)
        route_map[agent_name] = agent_name

    # 3. Connect entry point, conditional supervisor routing, and fallback exit
    builder.set_entry_point("supervisor_router")
    builder.add_conditional_edges(
        "supervisor_router",
        route_to_selected_agent,
        route_map,
    )
    builder.add_edge(FALLBACK_ROUTE, END)

    compiled = builder.compile(checkpointer=checkpointer)
    logger.info(
        "Orchestrator LangGraph compiled | routes=%s",
        list(route_map.keys()),
    )
    return compiled
