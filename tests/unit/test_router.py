"""Unit tests for the Supervisor Router node."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.agents.code_analyst import CodeAnalystAgent
from app.agents.registry import AgentRegistry
from app.graph.router_node import FALLBACK_ROUTE, create_supervisor_router_node
from tests.conftest import FakeLLMClient, FakeMCPClient


def _make_registry(llm: FakeLLMClient) -> AgentRegistry:
    registry = AgentRegistry()
    registry.register(CodeAnalystAgent(llm_client=llm, mcp_client=FakeMCPClient()))
    return registry


@pytest.mark.asyncio
async def test_router_selects_code_analyst_from_json() -> None:
    llm = FakeLLMClient(
        [
            AIMessage(
                content='{"agent": "code_analyst", "reason": "User asked to review a GitHub repo."}'
            )
        ]
    )
    registry = _make_registry(llm)
    router_node = create_supervisor_router_node(registry, llm)

    result = await router_node(
        {
            "messages": [HumanMessage(content="Review https://github.com/octocat/Hello-World")],
            "target_agent": None,
            "selected_agent": None,
            "routing_reason": None,
            "tool_call_count": 0,
            "final_response": None,
            "metadata": {},
        }
    )

    assert result["selected_agent"] == "code_analyst"
    assert "GitHub repo" in result["routing_reason"]


@pytest.mark.asyncio
async def test_router_handles_markdown_fenced_json() -> None:
    llm = FakeLLMClient(
        [
            AIMessage(
                content='```json\n{"agent": "fallback", "reason": "General cooking question."}\n```'
            )
        ]
    )
    registry = _make_registry(llm)
    router_node = create_supervisor_router_node(registry, llm)

    result = await router_node(
        {
            "messages": [HumanMessage(content="How do I make pasta?")],
            "target_agent": None,
            "selected_agent": None,
            "routing_reason": None,
            "tool_call_count": 0,
            "final_response": None,
            "metadata": {},
        }
    )

    assert result["selected_agent"] == FALLBACK_ROUTE


@pytest.mark.asyncio
async def test_router_respects_explicit_target_agent() -> None:
    llm = FakeLLMClient([])  # Should NOT even call the LLM
    registry = _make_registry(llm)
    router_node = create_supervisor_router_node(registry, llm)

    result = await router_node(
        {
            "messages": [HumanMessage(content="Analyze this repo")],
            "target_agent": "code_analyst",
            "selected_agent": None,
            "routing_reason": None,
            "tool_call_count": 0,
            "final_response": None,
            "metadata": {},
        }
    )

    assert result["selected_agent"] == "code_analyst"
    assert len(llm.calls) == 0


@pytest.mark.asyncio
async def test_router_heuristic_fallback_on_non_json_llm_output() -> None:
    llm = FakeLLMClient([AIMessage(content="Sure, let me look at that repo for you!")])
    registry = _make_registry(llm)
    router_node = create_supervisor_router_node(registry, llm)

    result = await router_node(
        {
            "messages": [HumanMessage(content="Please review https://github.com/octocat/Hello-World")],
            "target_agent": None,
            "selected_agent": None,
            "routing_reason": None,
            "tool_call_count": 0,
            "final_response": None,
            "metadata": {},
        }
    )

    assert result["selected_agent"] == "code_analyst"
