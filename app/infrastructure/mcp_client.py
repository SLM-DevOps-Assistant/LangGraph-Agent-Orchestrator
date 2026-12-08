"""Streamable HTTP client for the official GitHub MCP Server container (Dockerfile.mcp)."""

from __future__ import annotations

import itertools
import json
from typing import Any, Protocol

import httpx

from app.config import Settings
from app.core.errors import ToolPermissionError, UpstreamServiceError
from app.core.logging import get_logger

logger = get_logger("infrastructure.mcp_client")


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
    Async Streamable HTTP client targeting the `ghcr.io/github/github-mcp-server` container
    built via `Dockerfile.mcp` (default: http://localhost:8082).

    Authentication priority:
      1. Per-request `auth_token` (e.g., V2 user OAuth token passed via request metadata).
      2. Service-level `settings.mcp_github_token` (V1 read-only PAT for public repositories).
    """

    def __init__(self, settings: Settings) -> None:
        self._base_url = settings.mcp_server_url.rstrip("/")
        self._default_token = settings.mcp_github_token.strip()
        self._default_readonly = settings.mcp_readonly
        self._timeout = settings.mcp_timeout_seconds
        self._request_ids = itertools.count(1)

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
        """Validate agent tool permission and invoke `tools/call` over Streamable HTTP."""
        if tool_name not in allowed_tools:
            raise ToolPermissionError(tool_name=tool_name, agent_name=agent_name)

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
            readonly=readonly or self._default_readonly,
        )

        logger.info("GitHub MCP tools/call -> %s/ | tool=%s", self._base_url, tool_name)
        raw_text = await self._post_jsonrpc(payload, headers)
        return self._parse_tool_call_response(raw_text)

    async def list_tools(self, *, auth_token: str | None = None) -> list[dict[str, Any]]:
        """Query `tools/list` on the running GitHub MCP Server container."""
        payload = {
            "jsonrpc": "2.0",
            "id": next(self._request_ids),
            "method": "tools/list",
            "params": {},
        }
        headers = self._build_headers(auth_token=auth_token, readonly=self._default_readonly)
        raw_text = await self._post_jsonrpc(payload, headers)
        parsed = self._parse_jsonrpc_or_sse(raw_text)
        return list(parsed.get("result", {}).get("tools", []))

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

    async def _post_jsonrpc(self, payload: dict[str, Any], headers: dict[str, str]) -> str:
        url = f"{self._base_url}/"
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                response = await client.post(url, json=payload, headers=headers)
                response.raise_for_status()
                return response.text
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 401:
                raise UpstreamServiceError(
                    "GitHub MCP",
                    "HTTP 401 Unauthorized. The official github-mcp-server HTTP container requires "
                    "a Bearer token header even for public repositories. Set MCP_GITHUB_TOKEN "
                    "(a read-only public-repo PAT) in .env.",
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
