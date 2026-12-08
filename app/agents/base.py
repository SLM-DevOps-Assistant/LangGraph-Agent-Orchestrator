"""Base contract for all specialist agents plugged into the orchestrator."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class AgentMetadata:
    """Declarative descriptor used by both the Supervisor Router and frontend discovery API."""

    name: str
    display_name: str
    description: str
    version: str = "1.0.0"
    capabilities: tuple[str, ...] = field(default_factory=tuple)
    allowed_tools: tuple[str, ...] = field(default_factory=tuple)
    routing_examples: tuple[str, ...] = field(default_factory=tuple)

    def to_routing_summary(self) -> str:
        """Render a compact, token-efficient summary for the Supervisor Router prompt."""
        caps = ", ".join(self.capabilities) if self.capabilities else "general"
        examples = "; ".join(f'"{ex}"' for ex in self.routing_examples)
        lines = [
            f"- **{self.name}**: {self.description}",
            f"  Capabilities: {caps}",
        ]
        if examples:
            lines.append(f"  Examples: {examples}")
        return "\n".join(lines)


class BaseAgent(ABC):
    """
    Extension contract for adding new specialist agents to the orchestrator.

    To add a new agent (e.g., TestGeneratorAgent, SecurityAuditorAgent):
      1. Subclass `BaseAgent` and provide `metadata`.
      2. Implement `build_subgraph()` returning a compiled LangGraph graph (or node runnable)
         operating on `OrchestratorState`.
      3. Register an instance in `app/agents/bootstrap.py`.

    No changes to the Supervisor Router or top-level graph wiring are required.
    """

    @property
    @abstractmethod
    def metadata(self) -> AgentMetadata:
        """Return immutable metadata describing this agent."""

    @abstractmethod
    def build_subgraph(self) -> Any:
        """Build and return the compiled LangGraph subgraph for this agent."""
