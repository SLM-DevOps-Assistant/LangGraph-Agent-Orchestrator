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
    app_version: str = Field(default="0.2.0")
    environment: str = Field(default="development")
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000, ge=1, le=65535)
    debug: bool = Field(default=False)
    log_level: str = Field(default="INFO")

    # Frontend URL & CORS
    frontend_url: str = Field(
        default="http://localhost:3000",
        description="Base URL of the frontend application used for OAuth post-login redirects.",
    )
    cors_origins: str = Field(
        default="http://localhost:3000,http://localhost:5173",
        description="Comma-separated list of allowed frontend origins.",
    )

    # User Authentication Mode ("none" for local dev, "github" for cloud multi-user login)
    auth_mode: Literal["none", "github"] = Field(
        default="none",
        description=(
            "Authentication gate mode. Use 'none' for open local development, or 'github' in "
            "cloud deployments to require GitHub OAuth sign-in with signed HttpOnly cookies."
        ),
    )
    session_secret: str = Field(
        default="",
        description="HMAC secret for signing HttpOnly session cookies (falls back to TOKEN_ENCRYPTION_KEY).",
    )
    session_cookie_name: str = Field(
        default="slm_session",
        description="Name of the HttpOnly session cookie issued after GitHub sign-in.",
    )

    # LLM / SLM Backend (OpenAI-compatible)
    llm_base_url: str = Field(default="http://localhost:8080/v1")
    llm_api_key: str = Field(default="mock-key")
    llm_model: str = Field(default="deepseek-chat")
    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=8192, ge=64)
    llm_timeout_seconds: float = Field(default=60.0, gt=0)

    # LangGraph Checkpointer & Token Store (Memory or Redis)
    checkpointer_backend: Literal["memory", "redis"] = Field(default="memory")
    redis_url: str = Field(default="redis://localhost:6379")

    # PostgreSQL Relational Store (Users, Cross-Device Threads, Audit Logs)
    database_url: str = Field(
        default="",
        description=(
            "Explicit async SQLAlchemy DSN (e.g. postgresql+asyncpg://user:pass@postgres:5432/slm_devops). "
            "When empty in `auth_mode=github`, falls back to `default_database_url` if set."
        ),
    )
    default_database_url: str = Field(
        default="",
        description="Fallback Compose PostgreSQL DSN activated automatically when AUTH_MODE=github.",
    )
    database_echo: bool = Field(default=False)

    # Official GitHub MCP Server (Dockerfile.mcp Streamable HTTP on port 8082)
    mcp_server_url: str = Field(
        default="http://localhost:8082",
        description="Base URL of the running github-mcp-server Streamable HTTP container.",
    )
    mcp_github_token: str = Field(
        default="",
        description=(
            "Fallback read-only GitHub PAT used for public-repo queries when a user "
            "has not authenticated with GitHub OAuth."
        ),
    )
    mcp_readonly: bool = Field(
        default=True,
        description="Send X-MCP-Readonly: true header to enforce server-side read-only mode.",
    )
    mcp_timeout_seconds: float = Field(default=45.0, gt=0)

    # Sandbox MCP Server (Static Analysis & Multi-Language Test Execution on port 8083)
    sandbox_mcp_url: str = Field(
        default="http://localhost:8083",
        description="Base URL of the isolated sandbox_mcp container for static analysis and tests.",
    )
    sandbox_mcp_timeout_seconds: float = Field(default=210.0, gt=0)

    # Integrations MCP Server (GitLab parity + Public Read-Only Docker Hub on port 8084)
    integrations_mcp_url: str = Field(
        default="http://localhost:8084",
        description="Base URL of the integrations_mcp container for GitLab and Docker Hub.",
    )
    integrations_mcp_timeout_seconds: float = Field(default=45.0, gt=0)

    # GitLab OAuth App Configuration (enables per-user GitLab private repo & write access)
    gitlab_base_url: str = Field(default="https://gitlab.com")
    gitlab_oauth_client_id: str = Field(default="")
    gitlab_oauth_client_secret: str = Field(default="")
    gitlab_oauth_callback_url: str = Field(
        default="http://localhost:8000/api/v1/auth/gitlab/callback",
        description="Callback URL registered in your GitLab OAuth Application settings.",
    )
    gitlab_oauth_scopes: str = Field(
        default="api read_user read_repository write_repository",
        description="OAuth scopes requested during GitLab authorization.",
    )

    # GitHub OAuth App Configuration (enables private repository access per user)
    github_oauth_client_id: str = Field(default="")
    github_oauth_client_secret: str = Field(default="")
    github_oauth_callback_url: str = Field(
        default="http://localhost:8000/api/v1/auth/github/callback",
        description="Callback URL registered in your GitHub OAuth App settings.",
    )
    github_oauth_scopes: str = Field(
        default="repo,workflow,read:org",
        description="OAuth scopes requested during GitHub authorization.",
    )
    github_oauth_token_ttl_seconds: int = Field(
        default=86400 * 7,
        ge=300,
        description="TTL in seconds for stored user OAuth tokens (default: 7 days).",
    )
    token_encryption_key: str = Field(
        default="",
        description="Optional secret passphrase/Fernet key used to encrypt OAuth tokens at rest in Redis.",
    )

    # Safety & LLM Security Guardrails
    max_tool_calls_per_run: int = Field(default=16, ge=1, le=30)
    security_prompt_guard_enabled: bool = Field(
        default=True,
        description="Enable direct & indirect prompt-injection inspection and untrusted-data framing.",
    )
    security_block_direct_injection: bool = Field(
        default=True,
        description="Reject direct prompt injection / jailbreak attempts with HTTP 403.",
    )
    security_secret_scanner_enabled: bool = Field(
        default=True,
        description="Redact leaked API keys, tokens, PEM keys, and DB credentials across logs, tools, and outputs.",
    )
    security_output_guard_enabled: bool = Field(
        default=True,
        description="Validate generated outputs, artifacts, and commits for unsafe commands or secrets.",
    )
    security_max_untrusted_tool_chars: int = Field(
        default=32000,
        ge=2000,
        le=128000,
        description="Maximum character budget per untrusted external MCP tool output.",
    )
    devops_require_human_approval: bool = Field(
        default=True,
        description="Block autonomous DevOpsAgent write tool calls unless explicitly requested or approved by user.",
    )

    # GitHub App (Short-lived, repo-scoped read-only tokens for automated scanning)
    github_app_id: str = Field(default="", description="Numeric GitHub App ID.")
    github_app_slug: str = Field(
        default="",
        description="URL slug of the GitHub App (used to construct installation URLs).",
    )
    github_app_private_key: str = Field(
        default="",
        description="PEM-encoded RSA private key for signing GitHub App JWTs (supports escaped \\n).",
    )
    github_app_callback_url: str = Field(
        default="http://localhost:8000/api/v1/github-app/callback",
        description="Setup/callback URL configured on the GitHub App.",
    )

    # Automated Trivy Security Scanner
    scanner_enabled: bool = Field(default=True)
    scanner_poll_interval_seconds: int = Field(default=60, ge=10, le=3600)
    scanner_min_interval_minutes: int = Field(
        default=360,
        ge=360,
        le=10080,
        description="Minimum allowed scan schedule interval in minutes (6 hours matches Trivy DB updates).",
    )
    scanner_default_interval_minutes: int = Field(
        default=360,
        ge=360,
        le=10080,
        description="Default scan schedule interval in minutes (6 hours).",
    )
    scanner_max_concurrent: int = Field(default=2, ge=1, le=10)
    scanner_max_repos_per_user: int = Field(default=20, ge=1, le=100)
    scanner_trivy_db_refresh_hours: int = Field(default=6, ge=1, le=48)

    @property
    def cors_origin_list(self) -> list[str]:
        """Parse comma-separated CORS origins into a clean list."""
        origins = [o.strip() for o in self.cors_origins.split(",") if o.strip()]
        return origins or ["*"]

    @property
    def github_oauth_configured(self) -> bool:
        """Return True when both GitHub OAuth Client ID and Secret are set."""
        return bool(
            self.github_oauth_client_id.strip() and self.github_oauth_client_secret.strip()
        )

    @property
    def github_app_configured(self) -> bool:
        """Return True when GitHub App ID and private key are configured."""
        return bool(self.github_app_id.strip() and self.github_app_private_key.strip())

    @property
    def gitlab_oauth_configured(self) -> bool:
        """Return True when both GitLab OAuth Client ID and Secret are set."""
        return bool(
            self.gitlab_oauth_client_id.strip() and self.gitlab_oauth_client_secret.strip()
        )

    @property
    def resolved_session_secret(self) -> str:
        """Return explicit session_secret or fall back to configured OAuth/encryption secrets."""
        return (
            self.session_secret.strip()
            or self.token_encryption_key.strip()
            or self.github_oauth_client_secret.strip()
        )

    @property
    def resolved_database_url(self) -> str:
        """Return explicit `database_url`, or `default_database_url` when `auth_mode == 'github'`."""
        if self.database_url.strip():
            return self.database_url.strip()
        if self.auth_mode == "github":
            return self.default_database_url.strip()
        return ""


@lru_cache
def get_settings() -> Settings:
    """Return cached settings singleton."""
    return Settings()
