"""Unit tests for the AgentRegistry extensibility mechanism."""

from __future__ import annotations

from typing import Any

import pytest

from app.agents.base import AgentMetadata, BaseAgent
from app.agents.registry import AgentRegistry
from app.core.errors import AgentNotFoundError


class _DummyAgent(BaseAgent):
    def __init__(self, name: str) -> None:
        self._meta = AgentMetadata(
            name=name,
            display_name=f"Dummy {name}",
            description=f"Handles {name} tasks.",
            capabilities=(f"{name}_cap",),
            allowed_tools=("dummy_tool",),
        )

    @property
    def metadata(self) -> AgentMetadata:
        return self._meta

    def build_subgraph(self) -> Any:
        return lambda state: state


def test_register_and_discover_agents() -> None:
    registry = AgentRegistry()
    agent = _DummyAgent("code_analyst")
    registry.register(agent)

    assert registry.has("code_analyst")
    assert registry.get("code_analyst") is agent
    assert registry.list_names() == ["code_analyst"]
    assert "code_analyst" in registry.format_routing_catalog()


def test_duplicate_or_reserved_agent_names_rejected() -> None:
    registry = AgentRegistry()
    registry.register(_DummyAgent("code_analyst"))

    with pytest.raises(ValueError, match="already registered"):
        registry.register(_DummyAgent("code_analyst"))

    for reserved in ("supervisor", "fallback", "__end__", ""):
        with pytest.raises(ValueError, match="Invalid or reserved"):
            registry.register(_DummyAgent(reserved))


def test_get_unknown_agent_raises_not_found() -> None:
    registry = AgentRegistry()
    with pytest.raises(AgentNotFoundError):
        registry.get("nonexistent_agent")
