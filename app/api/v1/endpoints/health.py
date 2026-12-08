"""Health check endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.schemas.health import HealthResponse

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse, summary="Service health check")
@router.get("/api/v1/health", response_model=HealthResponse, include_in_schema=False)
async def health(request: Request) -> HealthResponse:
    """Return service liveness, active checkpointer backend, and registered agents."""
    settings = request.app.state.settings
    registry = request.app.state.registry
    return HealthResponse(
        status="ok",
        service=settings.app_name,
        version=settings.app_version,
        checkpointer=settings.checkpointer_backend,
        registered_agents=registry.list_names(),
    )
