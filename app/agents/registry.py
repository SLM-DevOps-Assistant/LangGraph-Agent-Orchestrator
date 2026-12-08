"""Central plugin registry for specialist agents."""

from __future__ import annotations

from app.agents.base import AgentMetadata, BaseAgent
from app.core.errors import AgentNotFoundError
from app.core.logging import get_logger

logger = get_logger("agents.registry")


class AgentRegistry:
    """
    In-memory registry holding all active specialist agents.

    Follows the Open/Closed Principle: new agents register themselves here, and
    the LangGraph builder, Supervisor Router, and `/api/v1/agents` endpoint
    automatically discover and wire them.
    """

    def __init__(self) -> None:
        self._agents: dict[str, BaseAgent] = {}

    def register(self, agent: BaseAgent) -> None:
        """Register a specialist agent by its unique `metadata.name`."""
        name = agent.metadata.name.strip()
        if not name or name in {"supervisor", "fallback", "__end__", "__start__"}:
            raise ValueError(f"Invalid or reserved agent name: '{name}'")
        if name in self._agents:
            raise ValueError(f"Agent '{name}' is already registered.")

        self._agents[name] = agent
        logger.info(
            "Registered agent '%s' (v%s) | tools=%s",
            name,
            agent.metadata.version,
            list(agent.metadata.allowed_tools),
        )

    def get(self, name: str) -> BaseAgent:
        """Retrieve a registered agent or raise AgentNotFoundError."""
        agent = self._agents.get(name)
        if agent is None:
            raise AgentNotFoundError(name)
        return agent

    def has(self, name: str) -> bool:
        """Return True if an agent with `name` is registered."""
        return name in self._agents

    def list_agents(self) -> list[BaseAgent]:
        """Return all registered agent instances in registration order."""
        return list(self._agents.values())

    def list_metadata(self) -> list[AgentMetadata]:
        """Return metadata descriptors for all registered agents."""
        return [agent.metadata for agent in self._agents.values()]

    def list_names(self) -> list[str]:
        """Return names of all registered agents."""
        return list(self._agents.keys())

    def format_routing_catalog(self) -> str:
        """Build the dynamic agent catalog injected into the Supervisor Router prompt."""
        if not self._agents:
            return "(No specialist agents currently registered.)"
        return "\n".join(agent.metadata.to_routing_summary() for agent in self._agents.values())
