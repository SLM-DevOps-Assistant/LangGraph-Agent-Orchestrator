"""Health and readiness schemas."""

from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Service liveness and configuration summary."""

    status: str = Field(default="ok")
    service: str
    version: str
    checkpointer: str
    registered_agents: list[str]
