"""Agent discovery endpoint for frontend capability listing."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.schemas.orchestrator import AgentCatalogResponse, AgentInfo

router = APIRouter(prefix="/api/v1", tags=["Agents"])


@router.get(
    "/agents",
    response_model=AgentCatalogResponse,
    summary="List all registered specialist agents",
)
async def list_agents(request: Request) -> AgentCatalogResponse:
    """Expose metadata of every active agent so the frontend can display capabilities."""
    registry = request.app.state.registry
    agents = [
        AgentInfo(
            name=meta.name,
            display_name=meta.display_name,
            description=meta.description,
            version=meta.version,
            capabilities=list(meta.capabilities),
            allowed_tools=list(meta.allowed_tools),
        )
        for meta in registry.list_metadata()
    ]
    return AgentCatalogResponse(count=len(agents), agents=agents)
