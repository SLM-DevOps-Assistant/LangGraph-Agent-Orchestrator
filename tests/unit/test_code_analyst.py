"""Unit tests for the V1 CodeAnalystAgent subgraph using official GitHub MCP read-only tools."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.agents.code_analyst import CodeAnalystAgent
from tests.conftest import FakeLLMClient, FakeMCPClient


@pytest.mark.asyncio
async def test_code_analyst_inspects_tree_and_files_then_returns_review() -> None:
    llm = FakeLLMClient(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_tree_1",
                        "name": "get_repository_tree",
                        "args": {"owner": "octocat", "repo": "Hello-World", "recursive": True},
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_file_1",
                        "name": "get_file_contents",
                        "args": {"owner": "octocat", "repo": "Hello-World", "path": "README.md"},
                    }
                ],
            ),
            AIMessage(content="## Overview\nClean repository with minor style notes."),
        ]
    )
    mcp = FakeMCPClient(
        outputs={
            "get_repository_tree": '{"tree": [{"path": "README.md", "type": "blob"}]}',
            "get_file_contents": "# Hello World\nSample repo.",
        }
    )

    agent = CodeAnalystAgent(llm_client=llm, mcp_client=mcp, max_tool_calls=5)
    subgraph = agent.build_subgraph()

    result = await subgraph.ainvoke(
        {
            "messages": [HumanMessage(content="Review https://github.com/octocat/Hello-World")],
            "target_agent": None,
            "selected_agent": "code_analyst",
            "routing_reason": "Code review",
            "tool_call_count": 0,
            "final_response": None,
            "metadata": {},
        }
    )

    assert result["tool_call_count"] == 2
    assert "Clean repository" in result["final_response"]
    assert [c["tool_name"] for c in mcp.calls] == ["get_repository_tree", "get_file_contents"]
    assert all(c["readonly"] is True for c in mcp.calls)


@pytest.mark.asyncio
async def test_code_analyst_blocks_write_tools() -> None:
    llm = FakeLLMClient(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_bad",
                        "name": "push_files",
                        "args": {"owner": "octocat", "repo": "Hello-World", "branch": "main"},
                    }
                ],
            ),
            AIMessage(content="I cannot push files; I am strictly read-only."),
        ]
    )
    mcp = FakeMCPClient()
    agent = CodeAnalystAgent(llm_client=llm, mcp_client=mcp, max_tool_calls=5)
    subgraph = agent.build_subgraph()

    result = await subgraph.ainvoke(
        {
            "messages": [HumanMessage(content="Push a fix to https://github.com/octocat/Hello-World")],
            "target_agent": None,
            "selected_agent": "code_analyst",
            "routing_reason": "Override",
            "tool_call_count": 0,
            "final_response": None,
            "metadata": {},
        }
    )

    assert len(mcp.calls) == 0
    assert "read-only" in result["final_response"]
    tool_msgs = [m for m in result["messages"] if m.type == "tool"]
    assert len(tool_msgs) == 1
    assert "PermissionError" in tool_msgs[0].content


@pytest.mark.asyncio
async def test_code_analyst_blocks_actions_trigger_tool() -> None:
    llm = FakeLLMClient(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_trigger",
                        "name": "actions_run_trigger",
                        "args": {"owner": "octocat", "repo": "Hello-World", "workflow_id": "ci.yml"},
                    }
                ],
            ),
            AIMessage(content="I can only read and diagnose CI runs, not trigger them."),
        ]
    )
    mcp = FakeMCPClient()
    agent = CodeAnalystAgent(llm_client=llm, mcp_client=mcp, max_tool_calls=5)
    subgraph = agent.build_subgraph()

    result = await subgraph.ainvoke(
        {
            "messages": [HumanMessage(content="Trigger CI on octocat/Hello-World")],
            "target_agent": None,
            "selected_agent": "code_analyst",
            "routing_reason": "Override",
            "tool_call_count": 0,
            "final_response": None,
            "auth_required": False,
            "metadata": {},
        }
    )

    assert len(mcp.calls) == 0
    tool_msgs = [m for m in result["messages"] if m.type == "tool"]
    assert "PermissionError" in tool_msgs[0].content


@pytest.mark.asyncio
async def test_code_analyst_enforces_max_tool_calls_cap() -> None:
    llm = FakeLLMClient(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "get_repository_tree",
                        "args": {"owner": "octocat", "repo": "Hello-World"},
                    }
                ],
            ),
            AIMessage(content="Final review after 1 tool call."),
        ]
    )
    mcp = FakeMCPClient()
    agent = CodeAnalystAgent(llm_client=llm, mcp_client=mcp, max_tool_calls=1)
    subgraph = agent.build_subgraph()

    result = await subgraph.ainvoke(
        {
            "messages": [HumanMessage(content="Review https://github.com/octocat/Hello-World")],
            "target_agent": None,
            "selected_agent": "code_analyst",
            "routing_reason": "Code review",
            "tool_call_count": 0,
            "final_response": None,
            "metadata": {},
        }
    )

    assert result["tool_call_count"] == 1
    assert llm.calls[1]["tools"] is None
    assert result["final_response"] == "Final review after 1 tool call."
