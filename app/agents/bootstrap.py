"""Agent registration bootstrap.

Add future specialist agents here (e.g., TestGeneratorAgent, SecurityAuditorAgent,
DevOpsDeployerAgent) with a single `registry.register(...)` call.
"""

from __future__ import annotations

from app.agents.code_analyst import CodeAnalystAgent
from app.agents.registry import AgentRegistry
from app.config import Settings
from app.infrastructure.llm_client import LLMClientProtocol
from app.infrastructure.mcp_client import MCPClientProtocol


def create_agent_registry(
    settings: Settings,
    llm_client: LLMClientProtocol,
    mcp_client: MCPClientProtocol,
) -> AgentRegistry:
    """Instantiate and register all enabled specialist agents."""
    registry = AgentRegistry()

    # V1 Specialist Agent: Public GitHub Repository Code Analyst
    registry.register(
        CodeAnalystAgent(
            llm_client=llm_client,
            mcp_client=mcp_client,
            max_tool_calls=settings.max_tool_calls_per_run,
        )
    )

    # Future V2+ agents plug in here without touching the router or graph builder:
    # registry.register(TestGeneratorAgent(llm_client=llm_client, mcp_client=mcp_client))
    # registry.register(SecurityAuditorAgent(llm_client=llm_client, mcp_client=mcp_client))
    # registry.register(DevOpsPipelineAgent(llm_client=llm_client, mcp_client=mcp_client))

    return registry
