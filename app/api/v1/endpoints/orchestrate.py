"""Primary gateway endpoint forwarding user prompts through the LangGraph orchestrator."""

from __future__ import annotations

from fastapi import APIRouter, Request, status
from langchain_core.messages import HumanMessage

from app.core.errors import AgentNotFoundError
from app.core.logging import get_logger
from app.schemas.orchestrator import OrchestrateRequest, OrchestrateResponse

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
      3. Return the selected agent, routing reason, final response, and tool metrics.
    """
    registry = request.app.state.registry
    graph = request.app.state.graph

    if body.target_agent and not registry.has(body.target_agent):
        raise AgentNotFoundError(body.target_agent)

    logger.info(
        "POST /api/v1/orchestrate | thread_id=%s | target_agent=%s",
        body.thread_id,
        body.target_agent or "auto",
    )

    config = {"configurable": {"thread_id": body.thread_id}}
    initial_state = {
        "messages": [HumanMessage(content=body.prompt)],
        "target_agent": body.target_agent,
        "selected_agent": None,
        "routing_reason": None,
        "tool_call_count": 0,
        "final_response": None,
        "metadata": body.metadata,
    }

    final_state = await graph.ainvoke(initial_state, config=config)

    return OrchestrateResponse(
        thread_id=body.thread_id,
        selected_agent=final_state.get("selected_agent") or "fallback",
        routing_reason=final_state.get("routing_reason") or "",
        response=final_state.get("final_response") or "No response generated.",
        tool_calls_made=final_state.get("tool_call_count", 0),
    )
