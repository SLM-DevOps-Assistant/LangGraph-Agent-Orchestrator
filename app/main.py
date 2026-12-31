"""FastAPI application factory and lifecycle management."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.agents.bootstrap import create_agent_registry
from app.agents.registry import AgentRegistry
from app.api.router import api_router
from app.config import Settings, get_settings
from app.core.errors import register_exception_handlers
from app.core.logging import get_logger, setup_logging
from app.core.session import SessionManager
from app.graph.builder import build_orchestrator_graph
from app.infrastructure.checkpointer import create_checkpointer
from app.infrastructure.database import DatabaseProtocol, create_database
from app.infrastructure.github_app import GitHubAppClient
from app.infrastructure.llm_client import LLMClientProtocol, OpenAICompatibleLLMClient
from app.infrastructure.mcp_client import HTTPMCPClient, MCPClientProtocol
from app.infrastructure.token_store import TokenStoreProtocol, create_token_store
from app.services.scan_orchestrator import ScanOrchestrator

logger = get_logger("main")


def create_app(
    *,
    settings: Settings | None = None,
    llm_client: LLMClientProtocol | None = None,
    mcp_client: MCPClientProtocol | None = None,
    registry: AgentRegistry | None = None,
    token_store: TokenStoreProtocol | None = None,
    database: DatabaseProtocol | None = None,
) -> FastAPI:
    """
    Create and configure the Agent Orchestrator FastAPI application.

    Accepts optional dependency overrides for clean integration testing.
    """
    app_settings = settings or get_settings()
    setup_logging(app_settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if app_settings.auth_mode == "github" and not app_settings.resolved_session_secret:
            raise RuntimeError(
                "AUTH_MODE=github requires SESSION_SECRET, TOKEN_ENCRYPTION_KEY, or GITHUB_OAUTH_CLIENT_SECRET."
            )

        logger.info(
            "Starting %s v%s | env=%s | auth_mode=%s | checkpointer=%s | llm=%s | github_mcp=%s | sandbox_mcp=%s | oauth=%s",
            app_settings.app_name,
            app_settings.app_version,
            app_settings.environment,
            app_settings.auth_mode,
            app_settings.checkpointer_backend,
            app_settings.llm_base_url,
            app_settings.mcp_server_url,
            app_settings.sandbox_mcp_url,
            "enabled" if app_settings.github_oauth_configured else "not-configured",
        )

        resolved_llm = llm_client or OpenAICompatibleLLMClient(app_settings)
        resolved_mcp = mcp_client or HTTPMCPClient(app_settings)

        async with (
            create_checkpointer(app_settings) as checkpointer,
            create_token_store(app_settings) as managed_token_store,
            create_database(app_settings) as managed_database,
        ):
            resolved_token_store = token_store or managed_token_store
            resolved_database = database or managed_database
            resolved_registry = registry or create_agent_registry(
                settings=app_settings,
                llm_client=resolved_llm,
                mcp_client=resolved_mcp,
                token_store=resolved_token_store,
            )
            compiled_graph = build_orchestrator_graph(
                registry=resolved_registry,
                llm_client=resolved_llm,
                checkpointer=checkpointer,
            )

            resolved_github_app = GitHubAppClient(app_settings)
            app.state.settings = app_settings
            app.state.registry = resolved_registry
            app.state.token_store = resolved_token_store
            app.state.database = resolved_database
            app.state.mcp_client = resolved_mcp
            app.state.llm_client = resolved_llm
            app.state.github_app = resolved_github_app
            app.state.scan_orchestrator = ScanOrchestrator(
                settings=app_settings,
                database=resolved_database,
                mcp_client=resolved_mcp,
                llm_client=resolved_llm,
                github_app=resolved_github_app,
            )
            app.state.graph = compiled_graph
            app.state.session_manager = SessionManager(
                secret=app_settings.resolved_session_secret,
                ttl_seconds=app_settings.github_oauth_token_ttl_seconds,
                cookie_name=app_settings.session_cookie_name,
                secure=app_settings.frontend_url.lower().startswith("https://"),
            )

            logger.info("Agent Orchestrator ready | agents=%s", resolved_registry.list_names())
            yield

        logger.info("Agent Orchestrator shut down cleanly")

    app = FastAPI(
        title=app_settings.app_name,
        version=app_settings.app_version,
        description=(
            "Extensible LangGraph multi-agent gateway that classifies incoming frontend prompts "
            "and dispatches them to registered specialist agents."
        ),
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # Enable CORS for frontend integration
    app.add_middleware(
        CORSMiddleware,
        allow_origins=app_settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_exception_handlers(app)
    app.include_router(api_router)

    return app


app = create_app()
