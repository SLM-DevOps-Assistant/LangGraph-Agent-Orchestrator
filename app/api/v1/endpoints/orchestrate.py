"""Primary gateway endpoint forwarding user prompts through the LangGraph orchestrator."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from urllib.parse import urlencode

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage

from app.agents.project_context import extract_project_context
from app.agents.shared_tools import detect_vcs_provider
from app.core.errors import AgentNotFoundError
from app.core.logging import get_logger
from app.core.session import resolve_user_id
from app.infrastructure.streaming import StreamEmitter, bind_stream_emitter, format_sse
from app.schemas.orchestrator import (
    DocumentArtifact,
    OrchestrateRequest,
    OrchestrateResponse,
    SecurityAdvisory,
)
from app.security import OutputGuard, PromptGuard, SecretScanner

logger = get_logger("api.v1.orchestrate")
router = APIRouter(prefix="/api/v1", tags=["Orchestrator Gateway"])


async def _attach_project_context(
    *,
    db: object,
    user_id: str | None,
    project_id: str | None,
    metadata: dict[str, object],
) -> None:
    """Resolve project context from Postgres when enabled, or normalize client-supplied local context."""
    if project_id:
        metadata["project_id"] = project_id
    if getattr(db, "enabled", False) and user_id and project_id:
        project = await db.get_project(user_id, project_id)  # type: ignore[attr-defined]
        if project is not None:
            metadata["project_context"] = project
            return
    # Local/open-dev fallback: normalize any client-supplied project_context so size caps apply.
    normalized = extract_project_context(metadata)
    if normalized is not None:
        metadata["project_context"] = normalized
    else:
        metadata.pop("project_context", None)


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

    db = request.app.state.database
    await _attach_project_context(
        db=db,
        user_id=user_id,
        project_id=body.project_id,
        metadata=metadata,
    )

    prompt_guard = PromptGuard(
        enabled=settings.security_prompt_guard_enabled,
        block_direct_injection=settings.security_block_direct_injection,
        max_tool_chars=settings.security_max_untrusted_tool_chars,
    )
    prompt_scan = prompt_guard.inspect_user_prompt(body.prompt)
    if prompt_scan.blocked:
        logger.warning(
            "Blocked direct prompt injection | user_id=%s | rules=%s",
            user_id or "anonymous",
            ",".join(prompt_scan.matched_rules),
        )
        if db.enabled:
            await db.record_audit(
                user_id=str(user_id or "anonymous"),
                event_type="security_prompt_blocked",
                thread_id=body.thread_id,
                selected_agent=body.target_agent or "security_guard",
                prompt_preview=f"[{','.join(prompt_scan.matched_rules)}] {body.prompt[:120]}",
                status_code=status.HTTP_403_FORBIDDEN,
            )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=prompt_scan.reason or "Request blocked by security guardrails.",
        )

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
            final_state.get("auth_provider")
            or detect_vcs_provider(final_state.get("messages") or [], metadata=metadata)
        )
        effective_user = str(user_id or body.thread_id)
        auth_url = f"/api/v1/auth/{auth_provider}/login?{urlencode({'user_id': effective_user})}"

    raw_artifacts = final_state.get("artifacts") or []
    selected_agent = final_state.get("selected_agent") or "fallback"
    secret_scanner = SecretScanner(enabled=settings.security_secret_scanner_enabled)
    routing_reason = secret_scanner.redact(final_state.get("routing_reason") or "").text
    raw_final_text = final_state.get("final_response") or "No response generated."
    tool_calls_made = int(final_state.get("tool_call_count", 0))

    output_guard = OutputGuard(
        enabled=settings.security_output_guard_enabled,
        secret_scanner=secret_scanner,
    )
    output_scan = output_guard.validate_response(
        raw_final_text,
        artifacts=[item for item in raw_artifacts if isinstance(item, dict)],
    )
    final_text = output_scan.response
    security_warnings = [SecurityAdvisory(**w.to_dict()) for w in output_scan.warnings]

    artifacts = [
        DocumentArtifact.model_validate(item)
        for item in raw_artifacts
        if isinstance(item, dict) and item.get("content")
    ]

    if security_warnings:
        logger.warning(
            "Security warnings on output | user_id=%s | agent=%s | codes=%s",
            user_id or "anonymous",
            selected_agent,
            ",".join(w.code for w in security_warnings),
        )

    if db.enabled and user_id:
        await db.append_chat_turn(
            user_id=user_id,
            thread_id=body.thread_id,
            prompt=secret_scanner.redact(body.prompt).text,
            response=final_text,
            selected_agent=selected_agent,
            routing_reason=routing_reason,
            tool_calls_made=tool_calls_made,
            auth_required=auth_required,
            auth_provider=auth_provider,
            artifacts=[art.model_dump() for art in artifacts],
            project_id=body.project_id,
        )
        await db.record_audit(
            user_id=user_id,
            event_type="chat",
            thread_id=body.thread_id,
            selected_agent=selected_agent,
            prompt_preview=secret_scanner.redact(body.prompt).text[:200],
            tool_calls_count=tool_calls_made,
            latency_ms=latency_ms,
            status_code=200,
        )
        if security_warnings:
            await db.record_audit(
                user_id=user_id,
                event_type="security_output_warning",
                thread_id=body.thread_id,
                selected_agent=selected_agent,
                prompt_preview=", ".join(w.code for w in security_warnings)[:200],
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
        security_warnings=security_warnings,
    )


@router.post(
    "/chat/stream",
    status_code=status.HTTP_200_OK,
    summary="Stream live tool status and token deltas via Server-Sent Events (SSE)",
)
@router.post(
    "/orchestrate/stream",
    status_code=status.HTTP_200_OK,
    summary="Streaming alias for /api/v1/orchestrate",
)
async def orchestrate_stream(body: OrchestrateRequest, request: Request) -> StreamingResponse:
    """
    Streaming gateway endpoint preserving all security guardrails, DB persistence,
    and audit logging while streaming live tool progress and token deltas over SSE.
    """
    settings = request.app.state.settings
    registry = request.app.state.registry
    graph = request.app.state.graph
    db = request.app.state.database

    if body.target_agent and not registry.has(body.target_agent):
        raise AgentNotFoundError(body.target_agent)

    metadata = dict(body.metadata)
    raw_user_id = body.user_id or (str(metadata["user_id"]) if metadata.get("user_id") else None)
    user_id = await resolve_user_id(request, explicit_user_id=raw_user_id)
    if user_id:
        metadata["user_id"] = user_id
    await _attach_project_context(
        db=db,
        user_id=user_id,
        project_id=body.project_id,
        metadata=metadata,
    )

    prompt_guard = PromptGuard(
        enabled=settings.security_prompt_guard_enabled,
        block_direct_injection=settings.security_block_direct_injection,
        max_tool_chars=settings.security_max_untrusted_tool_chars,
    )
    prompt_scan = prompt_guard.inspect_user_prompt(body.prompt)
    if prompt_scan.blocked:
        if db.enabled:
            await db.record_audit(
                user_id=str(user_id or "anonymous"),
                event_type="security_prompt_blocked",
                thread_id=body.thread_id,
                selected_agent=body.target_agent or "security_guard",
                prompt_preview=f"[{','.join(prompt_scan.matched_rules)}] {body.prompt[:120]}",
                status_code=status.HTTP_403_FORBIDDEN,
            )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=prompt_scan.reason or "Request blocked by security guardrails.",
        )

    scoped_thread_id = (
        f"{user_id}:{body.thread_id}" if settings.auth_mode == "github" and user_id else body.thread_id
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

    emitter = StreamEmitter()
    started = time.perf_counter()

    async def _run_graph() -> None:
        with bind_stream_emitter(emitter):
            try:
                final_state = await graph.ainvoke(initial_state, config=config)
                latency_ms = int((time.perf_counter() - started) * 1000)

                auth_required = bool(final_state.get("auth_required", False))
                auth_provider: str | None = None
                auth_url: str | None = None
                if auth_required:
                    auth_provider = str(
                        final_state.get("auth_provider")
                        or detect_vcs_provider(final_state.get("messages") or [], metadata=metadata)
                    )
                    effective_user = str(user_id or body.thread_id)
                    auth_url = f"/api/v1/auth/{auth_provider}/login?{urlencode({'user_id': effective_user})}"

                raw_artifacts = final_state.get("artifacts") or []
                selected_agent = final_state.get("selected_agent") or "fallback"
                secret_scanner = SecretScanner(enabled=settings.security_secret_scanner_enabled)
                routing_reason = secret_scanner.redact(final_state.get("routing_reason") or "").text
                raw_final_text = final_state.get("final_response") or "No response generated."
                tool_calls_made = int(final_state.get("tool_call_count", 0))

                output_guard = OutputGuard(
                    enabled=settings.security_output_guard_enabled,
                    secret_scanner=secret_scanner,
                )
                output_scan = output_guard.validate_response(
                    raw_final_text,
                    artifacts=[item for item in raw_artifacts if isinstance(item, dict)],
                )
                final_text = output_scan.response
                security_warnings = [SecurityAdvisory(**w.to_dict()) for w in output_scan.warnings]

                artifacts = [
                    DocumentArtifact.model_validate(item)
                    for item in raw_artifacts
                    if isinstance(item, dict) and item.get("content")
                ]

                if db.enabled and user_id:
                    await db.append_chat_turn(
                        user_id=user_id,
                        thread_id=body.thread_id,
                        prompt=secret_scanner.redact(body.prompt).text,
                        response=final_text,
                        selected_agent=selected_agent,
                        routing_reason=routing_reason,
                        tool_calls_made=tool_calls_made,
                        auth_required=auth_required,
                        auth_provider=auth_provider,
                        artifacts=[art.model_dump() for art in artifacts],
                        project_id=body.project_id,
                    )
                    await db.record_audit(
                        user_id=user_id,
                        event_type="chat",
                        thread_id=body.thread_id,
                        selected_agent=selected_agent,
                        prompt_preview=secret_scanner.redact(body.prompt).text[:200],
                        tool_calls_count=tool_calls_made,
                        latency_ms=latency_ms,
                        status_code=200,
                    )

                payload = OrchestrateResponse(
                    thread_id=body.thread_id,
                    selected_agent=selected_agent,
                    routing_reason=routing_reason,
                    response=final_text,
                    tool_calls_made=tool_calls_made,
                    auth_required=auth_required,
                    auth_provider=auth_provider,
                    auth_url=auth_url,
                    artifacts=artifacts,
                    security_warnings=security_warnings,
                )
                emitter.emit("done", payload.model_dump())
            except Exception as exc:
                logger.error("Streaming orchestration failed: %s", exc, exc_info=True)
                emitter.emit("error", {"detail": str(exc)})
            finally:
                emitter.close()

    async def _event_generator() -> AsyncIterator[str]:
        task = asyncio.create_task(_run_graph())
        try:
            while True:
                item = await emitter.queue.get()
                if item is None:
                    break
                yield format_sse(item["event"], item["data"])
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
