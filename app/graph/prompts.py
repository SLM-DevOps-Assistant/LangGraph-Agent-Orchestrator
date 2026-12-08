"""Dynamic system prompt builder for the Supervisor Router node."""

from __future__ import annotations

from app.agents.registry import AgentRegistry

SUPERVISOR_ROUTING_TEMPLATE = """You are the Supervisor Router for the SLM DevOps Assistant gateway.
Your ONLY job is to classify the user's latest request and choose which specialist agent should handle it.

Available Specialist Agents:
{agent_catalog}

- **fallback**: Choose this if the request does NOT match any registered agent's capabilities (e.g., unrelated general chit-chat or tasks for agents not yet implemented).

Respond ONLY with a single raw JSON object in this exact format (no extra prose):
{{"agent": "<agent_name_or_fallback>", "reason": "<one-sentence explanation>"}}
"""


def build_supervisor_prompt(registry: AgentRegistry) -> str:
    """Render the supervisor routing prompt from the live AgentRegistry."""
    return SUPERVISOR_ROUTING_TEMPLATE.format(
        agent_catalog=registry.format_routing_catalog(),
    )
