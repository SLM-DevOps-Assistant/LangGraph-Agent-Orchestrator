"""Primary gateway endpoint forwarding user prompts through the LangGraph orchestrator."""

from __future__ import annotations

import time
from urllib.parse import urlencode

from fastapi import APIRouter, Request, status
from langchain_core.messages import HumanMessage

from app.agents.shared_tools import detect_vcs_provider
from app.core.errors import AgentNotFoundError
from app.core.logging import get_logger
from app.core.session import resolve_user_id
from app.schemas.orchestrator import DocumentArtifact, OrchestrateRequest, OrchestrateResponse

logger = get_logger("api.v1.orchestrate")
router = APIRouter(prefix="/api/v1", tags=["Orchestrator Gateway"])


@router.post(
    "/orchestrate",
    response_model=OrchestrateResponse,
    status_code=status.HTTP_200_OK,
    summary="Route a user prompt to the appropriate specialist agent",
)
@router.post(
    "/chat",
    response_model=OrchestrateResponse,
    status_code=status.HTTP_200_OK,
    include_in_schema=True,
    summary="Frontend-friendly alias for /api/v1/orchestrate",
)
async def orchestrate(body: OrchestrateRequest, request: Request) -> OrchestrateResponse:
    """
    Gateway entrypoint:
      1. Validate optional explicit `target_agent` against the registry.
      2. Invoke the compiled LangGraph orchestrator with `thread_id` checkpointing.
      3. Return the selected agent, routing reason, final response, tool metrics, and OAuth hint.
    """
    settings = request.app.state.settings
    registry = request.app.state.registry
    graph = request.app.state.graph

    if body.target_agent and not registry.has(body.target_agent):
        raise AgentNotFoundError(body.target_agent)

    # Carry non-secret user_id in state metadata so agents resolve OAuth tokens dynamically
    # from TokenStore without ever persisting raw tokens inside LangGraph checkpoints.
    metadata = dict(body.metadata)
    raw_user_id = body.user_id or (str(metadata["user_id"]) if metadata.get("user_id") else None)
    user_id = await resolve_user_id(request, explicit_user_id=raw_user_id)
    if user_id:
        metadata["user_id"] = user_id

    # In cloud mode (`auth_mode == "github"`), scope LangGraph checkpoint threads per verified user.
    scoped_thread_id = (
        f"{user_id}:{body.thread_id}" if settings.auth_mode == "github" and user_id else body.thread_id
    )

    logger.info(
        "POST /api/v1/orchestrate | thread_id=%s | user_id=%s | target_agent=%s",
        body.thread_id,
        user_id or "anonymous",
        body.target_agent or "auto",
    )

    config = {"configurable": {"thread_id": scoped_thread_id}}
    initial_state = {
        "messages": [HumanMessage(content=body.prompt)],
        "target_agent": body.target_agent,
        "selected_agent": None,
        "agent_plan": [],
        "agent_step": 0,
        "agent_outputs": [],
        "artifacts": [],
        "routing_reason": None,
        "tool_call_count": 0,
        "final_response": None,
        "auth_required": False,
        "auth_provider": None,
        "metadata": metadata,
    }

    started = time.perf_counter()
    final_state = await graph.ainvoke(initial_state, config=config)
    latency_ms = int((time.perf_counter() - started) * 1000)

    auth_required = bool(final_state.get("auth_required", False))
    auth_provider: str | None = None
    auth_url: str | None = None
    if auth_required:
        auth_provider = str(
            final_state.get("auth_provider") or detect_vcs_provider(final_state.get("messages") or [])
        )
        effective_user = str(user_id or body.thread_id)
        auth_url = f"/api/v1/auth/{auth_provider}/login?{urlencode({'user_id': effective_user})}"

    raw_artifacts = final_state.get("artifacts") or []
    artifacts = [
        DocumentArtifact.model_validate(item)
        for item in raw_artifacts
        if isinstance(item, dict) and item.get("content")
    ]
    selected_agent = final_state.get("selected_agent") or "fallback"
    routing_reason = final_state.get("routing_reason") or ""
    final_text = final_state.get("final_response") or "No response generated."
    tool_calls_made = int(final_state.get("tool_call_count", 0))

    db = request.app.state.database
    if db.enabled and user_id:
        await db.append_chat_turn(
            user_id=user_id,
            thread_id=body.thread_id,
            prompt=body.prompt,
            response=final_text,
            selected_agent=selected_agent,
            routing_reason=routing_reason,
            tool_calls_made=tool_calls_made,
            auth_required=auth_required,
            auth_provider=auth_provider,
            artifacts=[art.model_dump() for art in artifacts],
        )
        await db.record_audit(
            user_id=user_id,
            event_type="chat",
            thread_id=body.thread_id,
            selected_agent=selected_agent,
            prompt_preview=body.prompt[:200],
            tool_calls_count=tool_calls_made,
            latency_ms=latency_ms,
            status_code=200,
        )

    return OrchestrateResponse(
        thread_id=body.thread_id,
        selected_agent=selected_agent,
        routing_reason=routing_reason,
        response=final_text,
        tool_calls_made=tool_calls_made,
        auth_required=auth_required,
        auth_provider=auth_provider,
        auth_url=auth_url,
        artifacts=artifacts,
    )
