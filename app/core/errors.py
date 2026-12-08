"""Domain exceptions and FastAPI exception handlers."""

from __future__ import annotations

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from app.core.logging import get_logger

logger = get_logger("core.errors")


class OrchestratorError(Exception):
    """Base exception for all orchestrator domain errors."""

    def __init__(self, message: str, status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class AgentNotFoundError(OrchestratorError):
    """Raised when a requested or routed agent is not registered."""

    def __init__(self, agent_name: str) -> None:
        super().__init__(
            message=f"Agent '{agent_name}' is not registered in the orchestrator.",
            status_code=status.HTTP_404_NOT_FOUND,
        )


class ToolPermissionError(OrchestratorError):
    """Raised when an agent attempts to invoke a tool outside its allow-list."""

    def __init__(self, tool_name: str, agent_name: str) -> None:
        super().__init__(
            message=f"Tool '{tool_name}' is not permitted for agent '{agent_name}'.",
            status_code=status.HTTP_403_FORBIDDEN,
        )


class UpstreamServiceError(OrchestratorError):
    """Raised when an upstream LLM or MCP server call fails."""

    def __init__(self, service: str, detail: str) -> None:
        super().__init__(
            message=f"Upstream {service} error: {detail}",
            status_code=status.HTTP_502_BAD_GATEWAY,
        )


def register_exception_handlers(app: FastAPI) -> None:
    """Attach consistent JSON error handlers to the FastAPI application."""

    @app.exception_handler(OrchestratorError)
    async def handle_orchestrator_error(_request: Request, exc: OrchestratorError) -> JSONResponse:
        logger.error("OrchestratorError (%d): %s", exc.status_code, exc.message)
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": type(exc).__name__, "detail": exc.message},
        )
