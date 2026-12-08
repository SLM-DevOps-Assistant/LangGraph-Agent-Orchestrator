"""Root FastAPI router aggregator."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.v1.endpoints import agents, health, orchestrate

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(agents.router)
api_router.include_router(orchestrate.router)
