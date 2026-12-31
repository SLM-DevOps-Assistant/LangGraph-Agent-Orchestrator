"""Multi-server MCP client routing to GitHub MCP (Streamable HTTP) and Sandbox MCP (REST)."""

from __future__ import annotations

import itertools
import json
from typing import Any, Protocol

import httpx

from app.config import Settings
from app.core.errors import ToolPermissionError, UpstreamServiceError
from app.core.logging import get_logger
from app.infrastructure.streaming import get_stream_emitter, humanize_tool_status
from app.security.prompt_guard import PromptGuard
from app.security.secret_scanner import SecretScanner

logger = get_logger("infrastructure.mcp_client")

SANDBOX_TOOLS: frozenset[str] = frozenset(
    {
        "run_static_analysis",
        "run_repository_tests",
        "verify_patch_and_tests",
        "validate_devops_configs",
        "run_trivy_scan",
    }
)

DOCKERHUB_TOOLS: frozenset[str] = frozenset(
    {
        "dockerhub_search_images",
        "dockerhub_get_repository",
        "dockerhub_list_tags",
    }
)

GITLAB_TOOLS: frozenset[str] = frozenset(
    {
        "gitlab_get_repository_tree",
        "gitlab_get_file_contents",
        "gitlab_search_code",
        "gitlab_get_commit",
        "gitlab_list_merge_requests",
        "gitlab_get_merge_request",
        "gitlab_list_issues",
        "gitlab_get_issue",
        "gitlab_create_issue",
        "gitlab_list_pipelines",
        "gitlab_list_pipeline_jobs",
        "gitlab_get_job_log",
        "gitlab_create_branch",
        "gitlab_push_files",
        "gitlab_create_or_update_file",
        "gitlab_create_merge_request",
    }
)

INTEGRATIONS_TOOLS: frozenset[str] = DOCKERHUB_TOOLS | GITLAB_TOOLS


class MCPClientProtocol(Protocol):
    """Protocol for MCP tool execution clients."""

    async def execute_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        allowed_tools: set[str],
        agent_name: str,
        auth_token: str | None = None,
        readonly: bool = True,
    ) -> str: ...

    async def list_tools(self, *, auth_token: str | None = None) -> list[dict[str, Any]]: ...


class HTTPMCPClient:
    """
    Unified async MCP client routing tool calls to the appropriate isolated MCP server:
      - GitHub MCP (`settings.mcp_server_url`, Streamable HTTP JSON-RPC 2.0 on `:8082`)
      - Sandbox MCP (`settings.sandbox_mcp_url`, REST `/tools/execute` on `:8083`)

    Authentication priority:
      1. Per-user GitHub OAuth `auth_token` resolved from `TokenStore`.
      2. Fallback read-only `settings.mcp_github_token` (for public repositories).
    """

    def __init__(self, settings: Settings) -> None:
        self._github_base_url = settings.mcp_server_url.rstrip("/")
        self._sandbox_base_url = settings.sandbox_mcp_url.rstrip("/")
        self._integrations_base_url = settings.integrations_mcp_url.rstrip("/")
        self._default_token = settings.mcp_github_token.strip()
        self._default_readonly = settings.mcp_readonly
        self._github_timeout = settings.mcp_timeout_seconds
        self._sandbox_timeout = settings.sandbox_mcp_timeout_seconds
        self._integrations_timeout = settings.integrations_mcp_timeout_seconds
        self._request_ids = itertools.count(1)
        self._secret_scanner = SecretScanner(enabled=settings.security_secret_scanner_enabled)
        self._prompt_guard = PromptGuard(
            enabled=settings.security_prompt_guard_enabled,
            block_direct_injection=settings.security_block_direct_injection,
            max_tool_chars=settings.security_max_untrusted_tool_chars,
        )

    async def execute_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        allowed_tools: set[str],
        agent_name: str,
        auth_token: str | None = None,
        readonly: bool = True,
    ) -> str:
        """Validate agent tool permission, execute MCP call, and scrub/frame untrusted output."""
        if tool_name not in allowed_tools:
            raise ToolPermissionError(tool_name=tool_name, agent_name=agent_name)

        # Compact SLMs frequently emit explicit JSON nulls for optional schema fields
        # (e.g. `tree_sha: null`); strip them so MCP servers do not fail type validation.
        arguments = {k: v for k, v in arguments.items() if v is not None}

        emitter = get_stream_emitter()
        if emitter is not None:
            emitter.emit_status(
                humanize_tool_status(tool_name),
                stage="tool",
                tool=tool_name,
                agent=agent_name,
            )

        if tool_name in SANDBOX_TOOLS:
            raw = await self._execute_sandbox_tool(tool_name, arguments, auth_token=auth_token)
            return self._sanitize_tool_result(tool_name, raw)

        if tool_name in INTEGRATIONS_TOOLS:
            raw = await self._execute_integrations_tool(
                tool_name,
                arguments,
                auth_token=auth_token,
                readonly=readonly,
            )
            return self._sanitize_tool_result(tool_name, raw)

        payload = {
            "jsonrpc": "2.0",
            "id": next(self._request_ids),
            "method": "tools/call",
            "params": {
                "name": tool_name,
                "arguments": arguments,
            },
        }
        headers = self._build_headers(
            auth_token=auth_token,
            readonly=readonly,
        )

        logger.info("GitHub MCP tools/call -> %s/ | tool=%s", self._github_base_url, tool_name)
        raw_text = await self._post_github_jsonrpc(payload, headers)
        parsed = self._parse_tool_call_response(raw_text)
        return self._sanitize_tool_result(tool_name, parsed)

    def _sanitize_tool_result(self, tool_name: str, raw_output: str) -> str:
        """Redact exposed secrets and neutralize/frame indirect prompt injections."""
        redacted = self._secret_scanner.redact(raw_output)
        if redacted.has_secrets:
            logger.warning(
                "Redacted %d leaked secret(s) (%s) from tool output | tool=%s",
                len(redacted.findings),
                ", ".join(redacted.secret_types),
                tool_name,
            )

        sanitized = self._prompt_guard.sanitize_tool_output(tool_name, redacted.text)
        if sanitized.injection_detected:
            logger.warning(
                "Neutralized indirect prompt injection in tool output | tool=%s | rules=%s",
                tool_name,
                ",".join(sanitized.injection_rules),
            )
        return sanitized.text

    async def list_tools(self, *, auth_token: str | None = None) -> list[dict[str, Any]]:
        """Query `tools/list` on the running GitHub MCP Server container."""
        payload = {
            "jsonrpc": "2.0",
            "id": next(self._request_ids),
            "method": "tools/list",
            "params": {},
        }
        headers = self._build_headers(auth_token=auth_token, readonly=self._default_readonly)
        raw_text = await self._post_github_jsonrpc(payload, headers)
        parsed = self._parse_jsonrpc_or_sse(raw_text)
        return list(parsed.get("result", {}).get("tools", []))

    async def _execute_sandbox_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        auth_token: str | None = None,
    ) -> str:
        """Dispatch static analysis or test execution to the isolated Sandbox MCP container."""
        result = await self.execute_sandbox_json(tool_name, arguments, auth_token=auth_token)
        if tool_name == "run_trivy_scan" and isinstance(result.get("findings"), list):
            compact_findings = [
                {
                    k: v
                    for k, v in {
                        "severity": item.get("severity"),
                        "category": item.get("category"),
                        "rule_id": item.get("rule_id"),
                        "target": item.get("target"),
                        "start_line": item.get("start_line"),
                        "package": item.get("package"),
                        "fixed_version": item.get("fixed_version"),
                        "title": str(item.get("title") or "")[:140],
                        "resolution": str(item.get("resolution") or "")[:160],
                    }.items()
                    if v not in (None, "")
                }
                for item in result["findings"][:15]
                if isinstance(item, dict)
            ]
            result = {
                "repo_url": result.get("repo_url"),
                "branch": result.get("branch"),
                "commit_sha": result.get("commit_sha"),
                "counts": result.get("counts"),
                "findings_total": len(result["findings"]),
                "findings": compact_findings,
            }
        elif tool_name == "validate_devops_configs":
            compacted: dict[str, Any] = {
                "repo_url": result.get("repo_url"),
                "branch": result.get("branch"),
                "status": result.get("status"),
                "valid": result.get("valid"),
                "errors_count": result.get("errors_count"),
                "warnings_count": result.get("warnings_count"),
            }
            for section_key in ("hadolint", "actionlint", "semgrep_iac", "yaml_checks"):
                section = result.get(section_key)
                if not isinstance(section, dict):
                    continue
                raw_items = section.get("findings") or section.get("issues") or []
                compacted[section_key] = {
                    "status": section.get("status"),
                    "errors_count": section.get("errors_count"),
                    "warnings_count": section.get("warnings_count"),
                    "findings": [
                        {
                            k: v
                            for k, v in {
                                "file": item.get("file") or item.get("path"),
                                "line": item.get("line"),
                                "code": item.get("code"),
                                "rule_id": item.get("rule_id"),
                                "level": item.get("level"),
                                "severity": item.get("severity"),
                                "message": str(item.get("message") or "")[:180],
                            }.items()
                            if v not in (None, "")
                        }
                        for item in raw_items[:6]
                        if isinstance(item, dict)
                    ],
                }
            result = compacted
        return json.dumps(result, indent=2)

    async def execute_sandbox_json(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        auth_token: str | None = None,
    ) -> dict[str, Any]:
        """Execute a Sandbox MCP tool and return its raw JSON result dictionary."""
        url = f"{self._sandbox_base_url}/tools/execute"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        effective_token = (auth_token or "").strip()
        if effective_token:
            headers["Authorization"] = f"Bearer {effective_token}"

        payload = {"name": tool_name, "arguments": arguments}
        logger.info("Sandbox MCP call -> %s | tool=%s", url, tool_name)

        try:
            async with httpx.AsyncClient(timeout=self._sandbox_timeout) as client:
                response = await client.post(url, json=payload, headers=headers)
                response.raise_for_status()
                data = response.json()
        except httpx.HTTPStatusError as exc:
            detail = f"HTTP {exc.response.status_code}: {exc.response.text}"
            logger.error("Sandbox MCP call failed: %s", detail)
            raise UpstreamServiceError("Sandbox MCP", detail) from exc
        except Exception as exc:
            logger.error("Sandbox MCP connection error: %s", exc, exc_info=True)
            raise UpstreamServiceError("Sandbox MCP", str(exc)) from exc

        result = data.get("result", data)
        return result if isinstance(result, dict) else {"raw": result}

    async def get_trivy_db_status(self) -> dict[str, Any]:
        """Query the Sandbox MCP Trivy DB cache metadata."""
        url = f"{self._sandbox_base_url}/trivy/db-status"
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                response = await client.get(url)
                response.raise_for_status()
                data = response.json()
                return data if isinstance(data, dict) else {}
        except Exception as exc:
            logger.warning("Failed to fetch Sandbox Trivy DB status: %s", exc)
            return {}

    async def _execute_integrations_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        auth_token: str | None = None,
        readonly: bool = True,
    ) -> str:
        """Dispatch GitLab or public read-only Docker Hub calls to Integrations MCP."""
        url = f"{self._integrations_base_url}/tools/execute"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if readonly:
            headers["X-MCP-Readonly"] = "true"
        # NEVER forward any auth token to Docker Hub (strictly public read-only policy)
        if tool_name in GITLAB_TOOLS and auth_token and auth_token.strip():
            headers["Authorization"] = f"Bearer {auth_token.strip()}"

        payload = {"name": tool_name, "arguments": arguments}
        logger.info("Integrations MCP call -> %s | tool=%s", url, tool_name)

        try:
            async with httpx.AsyncClient(timeout=self._integrations_timeout) as client:
                response = await client.post(url, json=payload, headers=headers)
                response.raise_for_status()
                data = response.json()
        except httpx.HTTPStatusError as exc:
            detail = f"HTTP {exc.response.status_code}: {exc.response.text}"
            logger.error("Integrations MCP call failed: %s", detail)
            raise UpstreamServiceError("Integrations MCP", detail) from exc
        except Exception as exc:
            logger.error("Integrations MCP connection error: %s", exc, exc_info=True)
            raise UpstreamServiceError("Integrations MCP", str(exc)) from exc

        result = data.get("result", data)
        return json.dumps(result, indent=2)

    def _build_headers(self, *, auth_token: str | None, readonly: bool) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        token = (auth_token or self._default_token).strip()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        if readonly:
            headers["X-MCP-Readonly"] = "true"
        return headers

    async def _post_github_jsonrpc(self, payload: dict[str, Any], headers: dict[str, str]) -> str:
        url = f"{self._github_base_url}/"
        try:
            async with httpx.AsyncClient(timeout=self._github_timeout) as client:
                response = await client.post(url, json=payload, headers=headers)
                response.raise_for_status()
                return response.text
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 401:
                raise UpstreamServiceError(
                    "GitHub MCP",
                    "HTTP 401 Unauthorized. Connect GitHub OAuth for private repositories "
                    "or set MCP_GITHUB_TOKEN in .env for public repositories.",
                ) from exc
            detail = f"HTTP {exc.response.status_code}: {exc.response.text}"
            logger.error("GitHub MCP HTTP call failed: %s", detail)
            raise UpstreamServiceError("GitHub MCP", detail) from exc
        except Exception as exc:
            logger.error("GitHub MCP connection error: %s", exc, exc_info=True)
            raise UpstreamServiceError("GitHub MCP", str(exc)) from exc

    @classmethod
    def _parse_jsonrpc_or_sse(cls, raw_text: str) -> dict[str, Any]:
        """Parse either Streamable HTTP SSE (`data: {...}`) or plain JSON-RPC response."""
        parsed: dict[str, Any] | None = None
        for line in raw_text.splitlines():
            if line.startswith("data: "):
                parsed = json.loads(line[6:])
                break
        if parsed is None:
            parsed = json.loads(raw_text)

        if "error" in parsed:
            raise UpstreamServiceError("GitHub MCP", str(parsed["error"]))
        return parsed

    @classmethod
    def _parse_tool_call_response(cls, raw_text: str) -> str:
        """
        Extract clean LLM-consumable text from MCP tool results, handling both
        `text` blocks and embedded `resource` blocks (returned by `get_file_contents`).
        """
        parsed = cls._parse_jsonrpc_or_sse(raw_text)
        result = parsed.get("result", {})
        content_blocks = result.get("content", [])

        if not isinstance(content_blocks, list) or not content_blocks:
            return json.dumps(result, indent=2)

        parts: list[str] = []
        for block in content_blocks:
            if not isinstance(block, dict):
                parts.append(str(block))
                continue

            block_type = block.get("type")
            if block_type == "text" and "text" in block:
                parts.append(str(block["text"]))
            elif block_type == "resource" and isinstance(block.get("resource"), dict):
                resource = block["resource"]
                uri = resource.get("uri", "")
                text = resource.get("text")
                if text is not None:
                    header = f"--- {uri} ---\n" if uri else ""
                    parts.append(f"{header}{text}")
                else:
                    parts.append(json.dumps(resource, indent=2))
            else:
                parts.append(json.dumps(block, indent=2))

        combined = "\n\n".join(parts)
        if result.get("isError"):
            return f"MCP Tool Error: {combined}"
        return combined
