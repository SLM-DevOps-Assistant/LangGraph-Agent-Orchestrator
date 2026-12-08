"""Supervisor Router node: classifies user intent and forwards to the right specialist agent."""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.messages import HumanMessage

from app.agents.registry import AgentRegistry
from app.core.logging import get_logger
from app.graph.prompts import build_supervisor_prompt
from app.graph.state import OrchestratorState
from app.infrastructure.llm_client import LLMClientProtocol

logger = get_logger("graph.router_node")

FALLBACK_ROUTE = "fallback"

_GITHUB_URL_PATTERN = re.compile(r"https?://(?:www\.)?github\.com/[\w.\-]+/[\w.\-]+", re.IGNORECASE)
_CODE_REVIEW_KEYWORDS = ("review", "analyze", "analyse", "audit", "inspect", "code quality", "bugs")


def create_supervisor_router_node(
    registry: AgentRegistry,
    llm_client: LLMClientProtocol,
) -> Callable[[OrchestratorState], Awaitable[dict[str, Any]]]:
    """
    Factory returning the async LangGraph supervisor router node.

    Decision precedence:
      1. Explicit caller override (`state['target_agent']`) if registered.
      2. LLM-based intent classification against the dynamic `AgentRegistry` catalog.
      3. Resilient heuristic fallback if an upstream SLM returns malformed non-JSON text.
    """

    async def supervisor_router_node(state: OrchestratorState) -> dict[str, Any]:
        # 1. Explicit target_agent override from the frontend/caller
        explicit_target = state.get("target_agent")
        if explicit_target:
            if registry.has(explicit_target):
                logger.info("Supervisor routing (explicit override) -> %s", explicit_target)
                return {
                    "selected_agent": explicit_target,
                    "routing_reason": f"Explicitly routed to '{explicit_target}' by request.",
                }
            logger.warning("Explicit target_agent '%s' not found; routing to fallback", explicit_target)
            return {
                "selected_agent": FALLBACK_ROUTE,
                "routing_reason": f"Requested agent '{explicit_target}' is not registered.",
            }

        latest_prompt = _extract_latest_user_prompt(state)
        if not latest_prompt:
            return {
                "selected_agent": FALLBACK_ROUTE,
                "routing_reason": "No user prompt provided to classify.",
            }

        # 2. LLM intent classification
        routing_messages = [
            {"role": "system", "content": build_supervisor_prompt(registry)},
            {"role": "user", "content": latest_prompt},
        ]

        try:
            ai_msg = await llm_client.chat(messages=routing_messages, tools=None, temperature=0.0)
            raw_content = str(ai_msg.content or "").strip()
            selected, reason = _parse_routing_decision(raw_content, registry, latest_prompt)
        except Exception as exc:
            logger.warning(
                "Supervisor LLM classification failed (%s); falling back to heuristic routing.",
                exc,
            )
            selected, reason = _heuristic_route(latest_prompt, registry)

        logger.info("Supervisor routing -> %s | reason=%s", selected, reason)
        return {
            "selected_agent": selected,
            "routing_reason": reason,
        }

    return supervisor_router_node


def route_to_selected_agent(state: OrchestratorState) -> str:
    """Conditional edge function reading the supervisor's decision from state."""
    return state.get("selected_agent") or FALLBACK_ROUTE


def _extract_latest_user_prompt(state: OrchestratorState) -> str:
    """Return the content of the most recent HumanMessage in state."""
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, HumanMessage):
            return str(msg.content).strip()
    return ""


def _parse_routing_decision(
    raw_text: str,
    registry: AgentRegistry,
    user_prompt: str,
) -> tuple[str, str]:
    """Parse strict JSON from the supervisor LLM, with safe fallback on malformed output."""
    cleaned = raw_text.strip()
    # Strip optional markdown code fences (e.g. ```json ... ```)
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    json_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if json_match:
        try:
            payload = json.loads(json_match.group(0))
            agent = str(payload.get("agent", "")).strip()
            reason = str(payload.get("reason", "Classified by supervisor.")).strip()
            if agent == FALLBACK_ROUTE or registry.has(agent):
                return agent, reason
            logger.warning("Supervisor returned unknown agent '%s'; using fallback.", agent)
            return FALLBACK_ROUTE, f"Unrecognized agent '{agent}' selected by classifier."
        except json.JSONDecodeError:
            pass

    logger.debug("Supervisor returned non-JSON output; applying heuristic fallback.")
    return _heuristic_route(user_prompt, registry)


def _heuristic_route(user_prompt: str, registry: AgentRegistry) -> tuple[str, str]:
    """Lightweight deterministic fallback for mock/unstructured SLM outputs."""
    lower = user_prompt.lower()
    if registry.has("code_analyst"):
        if _GITHUB_URL_PATTERN.search(user_prompt):
            return (
                "code_analyst",
                "Detected public GitHub repository URL for code analysis.",
            )
        if any(keyword in lower for keyword in _CODE_REVIEW_KEYWORDS) and (
            "github" in lower or "repo" in lower or "code" in lower
        ):
            return (
                "code_analyst",
                "Detected repository code review intent.",
            )

    return (
        FALLBACK_ROUTE,
        "Request does not match any currently registered specialist agent.",
    )
