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
from app.infrastructure.token_store import TokenStoreProtocol


def create_agent_registry(
    settings: Settings,
    llm_client: LLMClientProtocol,
    mcp_client: MCPClientProtocol,
    token_store: TokenStoreProtocol | None = None,
) -> AgentRegistry:
    """Instantiate and register all enabled specialist agents."""
    registry = AgentRegistry()

    # Specialist Agent: Code Analyst (GitHub repo review, CI diagnosis, static analysis & tests)
    registry.register(
        CodeAnalystAgent(
            llm_client=llm_client,
            mcp_client=mcp_client,
            token_store=token_store,
            max_tool_calls=settings.max_tool_calls_per_run,
        )
    )

    return registry
