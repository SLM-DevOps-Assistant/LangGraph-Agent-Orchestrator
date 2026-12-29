"""Unit tests for the Supervisor Router node (single-agent and multi-agent planning)."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.agents.code_analyst import CodeAnalystAgent
from app.agents.documentation import DocumentationAgent
from app.agents.registry import AgentRegistry
from app.graph.router_node import FALLBACK_ROUTE, create_supervisor_router_node
from tests.conftest import FakeLLMClient, FakeMCPClient


def _make_registry(llm: FakeLLMClient) -> AgentRegistry:
    registry = AgentRegistry()
    mcp = FakeMCPClient()
    registry.register(CodeAnalystAgent(llm_client=llm, mcp_client=mcp))
    registry.register(DocumentationAgent(llm_client=llm, mcp_client=mcp))
    return registry


def _base_state(prompt: str, target_agent: str | None = None) -> dict:
    return {
        "messages": [HumanMessage(content=prompt)],
        "target_agent": target_agent,
        "selected_agent": None,
        "agent_plan": [],
        "agent_step": 0,
        "agent_outputs": [],
        "routing_reason": None,
        "tool_call_count": 0,
        "final_response": None,
        "auth_required": False,
        "metadata": {},
    }


@pytest.mark.asyncio
async def test_router_selects_code_analyst_from_json() -> None:
    llm = FakeLLMClient(
        [
            AIMessage(
                content='{"agents": ["code_analyst"], "reason": "User asked to review a GitHub repo."}'
            )
        ]
    )
    router_node = create_supervisor_router_node(_make_registry(llm), llm)
    result = await router_node(_base_state("Review https://github.com/octocat/Hello-World"))

    assert result["agent_plan"] == ["code_analyst"]
    assert result["selected_agent"] == "code_analyst"
    assert "GitHub repo" in result["routing_reason"]


@pytest.mark.asyncio
async def test_router_builds_multi_agent_plan_from_json() -> None:
    llm = FakeLLMClient(
        [
            AIMessage(
                content=(
                    '{"agents": ["code_analyst", "documentation_agent"], '
                    '"reason": "User asked for PR bug review and outdated docs check."}'
                )
            )
        ]
    )
    router_node = create_supervisor_router_node(_make_registry(llm), llm)
    result = await router_node(
        _base_state("Review PR #1 on https://github.com/owner/repo and flag outdated docs")
    )

    assert result["agent_plan"] == ["code_analyst", "documentation_agent"]
    assert result["selected_agent"] == "code_analyst,documentation_agent"


@pytest.mark.asyncio
async def test_router_handles_markdown_fenced_json() -> None:
    llm = FakeLLMClient(
        [
            AIMessage(
                content='```json\n{"agents": ["fallback"], "reason": "General cooking question."}\n```'
            )
        ]
    )
    router_node = create_supervisor_router_node(_make_registry(llm), llm)
    result = await router_node(_base_state("How do I make pasta?"))

    assert result["selected_agent"] == FALLBACK_ROUTE
    assert result["agent_plan"] == []


@pytest.mark.asyncio
async def test_router_respects_explicit_target_agent() -> None:
    llm = FakeLLMClient([])
    router_node = create_supervisor_router_node(_make_registry(llm), llm)
    result = await router_node(_base_state("Analyze this repo", target_agent="code_analyst"))

    assert result["selected_agent"] == "code_analyst"
    assert result["agent_plan"] == ["code_analyst"]
    assert len(llm.calls) == 0


@pytest.mark.asyncio
async def test_router_heuristic_fallback_on_non_json_llm_output() -> None:
    llm = FakeLLMClient([AIMessage(content="Sure, let me look at that repo for you!")])
    router_node = create_supervisor_router_node(_make_registry(llm), llm)
    result = await router_node(
        _base_state("Please review https://github.com/octocat/Hello-World")
    )

    assert result["selected_agent"] == "code_analyst"
    assert result["agent_plan"] == ["code_analyst"]
