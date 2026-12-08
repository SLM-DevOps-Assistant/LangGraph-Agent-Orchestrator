"""Application configuration loaded from environment variables and .env."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime settings for the Agent Orchestrator gateway."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Service Metadata & Networking
    app_name: str = Field(default="Agent Orchestrator")
    app_version: str = Field(default="0.1.0")
    environment: str = Field(default="development")
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000, ge=1, le=65535)
    debug: bool = Field(default=False)
    log_level: str = Field(default="INFO")

    # Frontend CORS
    cors_origins: str = Field(
        default="http://localhost:3000,http://localhost:5173",
        description="Comma-separated list of allowed frontend origins.",
    )

    # LLM / SLM Backend (OpenAI-compatible)
    llm_base_url: str = Field(default="http://localhost:8080/v1")
    llm_api_key: str = Field(default="mock-key")
    llm_model: str = Field(default="deepseek-chat")
    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=4096, ge=64)
    llm_timeout_seconds: float = Field(default=60.0, gt=0)

    # LangGraph Checkpointer (Conversation Memory)
    checkpointer_backend: Literal["memory", "redis"] = Field(default="memory")
    redis_url: str = Field(default="redis://localhost:6379")

    # Official GitHub MCP Server (Dockerfile.mcp Streamable HTTP on port 8082)
    mcp_server_url: str = Field(
        default="http://localhost:8082",
        description="Base URL of the running github-mcp-server Streamable HTTP container.",
    )
    mcp_github_token: str = Field(
        default="",
        description=(
            "Static read-only GitHub PAT used by V1 public-repo queries when no per-user "
            "OAuth token is supplied in request metadata."
        ),
    )
    mcp_readonly: bool = Field(
        default=True,
        description="Send X-MCP-Readonly: true header to enforce server-side read-only mode.",
    )
    mcp_timeout_seconds: float = Field(default=45.0, gt=0)

    # Safety Guardrails
    max_tool_calls_per_run: int = Field(default=10, ge=1, le=30)

    @property
    def cors_origin_list(self) -> list[str]:
        """Parse comma-separated CORS origins into a clean list."""
        origins = [o.strip() for o in self.cors_origins.split(",") if o.strip()]
        return origins or ["*"]


@lru_cache
def get_settings() -> Settings:
    """Return cached settings singleton."""
    return Settings()
