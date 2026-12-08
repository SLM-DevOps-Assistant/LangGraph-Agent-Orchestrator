"""Shared pytest fixtures and lightweight test doubles."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage

from app.config import Settings
from app.core.errors import ToolPermissionError


class FakeLLMClient:
    """Deterministic scripted LLM client for unit and integration tests."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> AIMessage:
        self.calls.append({"messages": messages, "tools": tools, "temperature": temperature})
        if not self._responses:
            raise AssertionError("FakeLLMClient ran out of scripted responses.")
        return self._responses.pop(0)


class FakeMCPClient:
    """Deterministic in-memory MCP tool client enforcing agent tool allow-lists."""

    def __init__(self, outputs: dict[str, str] | None = None) -> None:
        self._outputs = outputs or {}
        self.calls: list[dict[str, Any]] = []

    async def execute_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        allowed_tools: set[str],
        agent_name: str,
        auth_token: str | None = None,
        readonly: bool = True,
    ) -> str:
        if tool_name not in allowed_tools:
            raise ToolPermissionError(tool_name=tool_name, agent_name=agent_name)
        self.calls.append(
            {
                "tool_name": tool_name,
                "arguments": arguments,
                "agent_name": agent_name,
                "auth_token": auth_token,
                "readonly": readonly,
            }
        )
        return self._outputs.get(tool_name, f"Result for {tool_name}({arguments})")

    async def list_tools(self, *, auth_token: str | None = None) -> list[dict[str, Any]]:
        return []


@pytest.fixture
def test_settings() -> Settings:
    """Isolated settings using in-memory checkpointer for fast tests."""
    return Settings(
        checkpointer_backend="memory",
        llm_base_url="http://mock-slm:8080/v1",
        llm_api_key="test-key",
        mcp_server_url="http://github-mcp:8082",
        mcp_github_token="ghp_testtoken1234567890123456789012345678",
        mcp_readonly=True,
        max_tool_calls_per_run=5,
    )
