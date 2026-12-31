"""Supervisor Router node: classifies intent into a single-agent or multi-agent execution plan."""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.messages import HumanMessage

from app.agents.project_context import append_project_context, extract_project_repo_url
from app.agents.registry import AgentRegistry
from app.core.logging import get_logger
from app.graph.prompts import build_supervisor_prompt
from app.graph.state import OrchestratorState
from app.infrastructure.llm_client import LLMClientProtocol
from app.infrastructure.streaming import get_stream_emitter, suppress_token_stream

logger = get_logger("graph.router_node")

FALLBACK_ROUTE = "fallback"

_GITHUB_URL_PATTERN = re.compile(
    r"https?://(?:www\.)?(?:github\.com|gitlab\.com)/[\w.\-]+/[\w.\-]+",
    re.IGNORECASE,
)
_CODE_REVIEW_KEYWORDS = (
    "review",
    "analyze",
    "analyse",
    "audit",
    "security",
    "static analysis",
    "ci",
    "workflow",
    "actions",
)
_DOCS_KEYWORDS = (
    "readme",
    "docstring",
    "docstrings",
    "documentation",
    "outdated doc",
    "outdated docs",
    "api doc",
    "explain",
    "document",
)
_TEST_DEBUG_KEYWORDS = (
    "generate test",
    "generate unit test",
    "write test",
    "write unit test",
    "add test",
    "add unit test",
    "unit test",
    "integration test",
    "regression test",
    "coverage",
    "debug",
    "fix failing",
    "fix the failing",
    "fix bug",
    "fix the bug",
    "propose a fix",
    "patch",
)
_DEVOPS_KEYWORDS = (
    "dockerfile",
    "docker-compose",
    "docker compose",
    "docker hub",
    "dockerhub",
    "docker image",
    "containerize",
    "dockerize",
    "ci/cd",
    "ci pipeline",
    "github actions workflow",
    "gitlab ci",
    ".gitlab-ci",
    "create a workflow",
    "generate a workflow",
    "harden",
    "kubernetes",
    "k8s",
    "helm",
    "nginx",
    "deployment",
    "deploy",
    "production readiness",
)


def create_supervisor_router_node(
    registry: AgentRegistry,
    llm_client: LLMClientProtocol,
) -> Callable[[OrchestratorState], Awaitable[dict[str, Any]]]:
    """
    Factory returning the async LangGraph supervisor router node.

    Decision precedence:
      1. Explicit caller override (`state['target_agent']`) if registered.
      2. LLM-based intent classification supporting single-agent or multi-agent plans.
      3. Resilient heuristic fallback if an upstream SLM returns malformed non-JSON text.
    """

    async def supervisor_router_node(state: OrchestratorState) -> dict[str, Any]:
        # 1. Explicit target_agent override from the frontend/caller
        explicit_target = state.get("target_agent")
        if explicit_target:
            if registry.has(explicit_target):
                logger.info("Supervisor routing (explicit override) -> [%s]", explicit_target)
                return {
                    "agent_plan": [explicit_target],
                    "agent_step": 0,
                    "selected_agent": explicit_target,
                    "routing_reason": f"Explicitly routed to '{explicit_target}' by request.",
                }
            logger.warning("Explicit target_agent '%s' not found; routing to fallback", explicit_target)
            return {
                "agent_plan": [],
                "agent_step": 0,
                "selected_agent": FALLBACK_ROUTE,
                "routing_reason": f"Requested agent '{explicit_target}' is not registered.",
            }

        latest_prompt = _extract_latest_user_prompt(state)
        if not latest_prompt:
            return {
                "agent_plan": [],
                "agent_step": 0,
                "selected_agent": FALLBACK_ROUTE,
                "routing_reason": "No user prompt provided to classify.",
            }

        # 2. LLM intent classification (mute raw JSON tokens from user stream)
        emitter = get_stream_emitter()
        if emitter is not None:
            emitter.emit_status("Routing request", stage="routing")

        project_repo_url = extract_project_repo_url(state.get("metadata"))
        effective_routing_prompt = (
            f"[Attached Project Repository: {project_repo_url}]\n{latest_prompt}"
            if project_repo_url and project_repo_url not in latest_prompt
            else latest_prompt
        )
        routing_messages = [
            {
                "role": "system",
                "content": append_project_context(
                    build_supervisor_prompt(registry),
                    state.get("metadata"),
                    include_files=False,
                ),
            },
            {"role": "user", "content": effective_routing_prompt},
        ]

        try:
            with suppress_token_stream():
                ai_msg = await llm_client.chat(messages=routing_messages, tools=None, temperature=0.0)
            raw_content = str(ai_msg.content or "").strip()
            plan, reason = _parse_routing_decision(raw_content, registry, effective_routing_prompt)
        except Exception as exc:
            logger.warning(
                "Supervisor LLM classification failed (%s); falling back to heuristic routing.",
                exc,
            )
            plan, reason = _heuristic_route(effective_routing_prompt, registry)

        if emitter is not None and plan:
            names = [registry.get(a).metadata.display_name for a in plan if registry.has(a)]
            emitter.emit_status(
                f"Assigned to {' → '.join(names)}",
                stage="agent",
                agent=",".join(plan),
            )

        if not plan:
            logger.info("Supervisor routing -> fallback | reason=%s", reason)
            return {
                "agent_plan": [],
                "agent_step": 0,
                "selected_agent": FALLBACK_ROUTE,
                "routing_reason": reason,
            }

        selected_label = ",".join(plan)
        logger.info("Supervisor routing -> %s | reason=%s", plan, reason)
        return {
            "agent_plan": plan,
            "agent_step": 0,
            "selected_agent": selected_label,
            "routing_reason": reason,
        }

    return supervisor_router_node


def route_to_first_agent(state: OrchestratorState) -> str:
    """Conditional edge selecting the first agent in `agent_plan`, or `fallback`."""
    plan = state.get("agent_plan") or []
    if plan:
        return plan[0]
    return FALLBACK_ROUTE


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
) -> tuple[list[str], str]:
    """
    Parse strict JSON from the supervisor LLM.
    Supports both `{"agents": ["a", "b"], "reason": "..."}` and legacy `{"agent": "a", "reason": "..."}`.
    """
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    json_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if json_match:
        try:
            payload = json.loads(json_match.group(0))
            reason = str(payload.get("reason", "Classified by supervisor.")).strip()

            raw_candidates: list[str] = []
            if isinstance(payload.get("agents"), list):
                raw_candidates = [str(a).strip() for a in payload["agents"] if str(a).strip()]
            elif payload.get("agent"):
                raw_candidates = [str(payload["agent"]).strip()]

            if not raw_candidates or raw_candidates == [FALLBACK_ROUTE]:
                return [], reason

            valid_plan: list[str] = []
            for candidate in raw_candidates:
                if candidate == FALLBACK_ROUTE:
                    continue
                if registry.has(candidate) and candidate not in valid_plan:
                    valid_plan.append(candidate)

            if valid_plan:
                return valid_plan, reason

            logger.warning("Supervisor returned unknown agent(s) %s; using fallback.", raw_candidates)
            return [], f"Unrecognized agent(s) {raw_candidates} selected by classifier."
        except json.JSONDecodeError:
            pass

    logger.debug("Supervisor returned non-JSON output; applying heuristic fallback.")
    return _heuristic_route(user_prompt, registry)


def _heuristic_route(user_prompt: str, registry: AgentRegistry) -> tuple[list[str], str]:
    """Lightweight deterministic fallback for mock/unstructured SLM outputs."""
    lower = user_prompt.lower()
    has_repo_context = bool(
        _GITHUB_URL_PATTERN.search(user_prompt)
        or "github" in lower
        or "gitlab" in lower
        or "docker hub" in lower
        or "dockerhub" in lower
        or "repo" in lower
        or "pr " in lower
        or "mr " in lower
        or "pull request" in lower
        or "merge request" in lower
        or "issue" in lower
        or "dockerfile" in lower
        or "docker-compose" in lower
        or "code" in lower
    )

    wants_docs = registry.has("documentation_agent") and any(k in lower for k in _DOCS_KEYWORDS)
    wants_test_debug = registry.has("test_debug_agent") and any(
        k in lower for k in _TEST_DEBUG_KEYWORDS
    )
    wants_devops = registry.has("devops_agent") and any(k in lower for k in _DEVOPS_KEYWORDS)
    wants_analysis = registry.has("code_analyst") and any(
        k in lower for k in _CODE_REVIEW_KEYWORDS
    )

    if has_repo_context:
        plan: list[str] = []
        if wants_analysis:
            plan.append("code_analyst")
        if wants_test_debug:
            plan.append("test_debug_agent")
        if wants_devops:
            plan.append("devops_agent")
        if wants_docs:
            plan.append("documentation_agent")
        if plan:
            return (
                plan,
                f"Detected intent matching {', '.join(plan)}.",
            )
        if registry.has("code_analyst") and (
            bool(_GITHUB_URL_PATTERN.search(user_prompt)) or "bugs" in lower or "test" in lower
        ):
            return (
                ["code_analyst"],
                "Detected repository/PR code analysis intent.",
            )

    return (
        [],
        "Request does not match any currently registered specialist agent.",
    )
