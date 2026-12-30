"""Agent registration bootstrap.

Add future specialist agents here (e.g., TestGeneratorAgent, SecurityAuditorAgent,
DevOpsDeployerAgent) with a single `registry.register(...)` call.
"""

from __future__ import annotations

from app.agents.code_analyst import CodeAnalystAgent
from app.agents.devops import DevOpsAgent
from app.agents.documentation import DocumentationAgent
from app.agents.registry import AgentRegistry
from app.agents.test_debugger import TestDebuggerAgent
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

    # Specialist 1: Code Analyst (repo & PR review, static analysis, tests, CI diagnosis)
    registry.register(
        CodeAnalystAgent(
            llm_client=llm_client,
            mcp_client=mcp_client,
            token_store=token_store,
            max_tool_calls=settings.max_tool_calls_per_run,
        )
    )

    # Specialist 2: Documentation Agent (explanations, README/docstrings/API docs, PR doc-drift)
    registry.register(
        DocumentationAgent(
            llm_client=llm_client,
            mcp_client=mcp_client,
            token_store=token_store,
            max_tool_calls=settings.max_tool_calls_per_run,
        )
    )

    # Specialist 3: Test Generation & Debugging Agent (coverage, debugging, test gen, sandbox verification)
    registry.register(
        TestDebuggerAgent(
            llm_client=llm_client,
            mcp_client=mcp_client,
            token_store=token_store,
            max_tool_calls=settings.max_tool_calls_per_run,
        )
    )

    # Specialist 4: DevOps, CI/CD & Deployment Assistance Agent (Docker, CI/CD, K8s, IaC validation)
    registry.register(
        DevOpsAgent(
            llm_client=llm_client,
            mcp_client=mcp_client,
            token_store=token_store,
            max_tool_calls=settings.max_tool_calls_per_run,
            require_human_approval=settings.devops_require_human_approval,
        )
    )

    return registry
