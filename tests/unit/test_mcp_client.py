"""Unit tests for HTTPMCPClient targeting the official GitHub MCP Server (Streamable HTTP)."""

from __future__ import annotations

import pytest

from app.config import Settings
from app.core.errors import ToolPermissionError
from app.infrastructure.mcp_client import HTTPMCPClient


@pytest.mark.asyncio
async def test_mcp_client_rejects_disallowed_tool() -> None:
    client = HTTPMCPClient(Settings(mcp_server_url="http://localhost:8082"))

    with pytest.raises(ToolPermissionError):
        await client.execute_tool(
            "push_files",
            {"owner": "octocat", "repo": "Hello-World", "branch": "main"},
            allowed_tools={"get_repository_tree", "get_file_contents"},
            agent_name="code_analyst",
        )


def test_build_headers_prefers_per_request_token_over_default() -> None:
    client = HTTPMCPClient(
        Settings(
            mcp_server_url="http://localhost:8082",
            mcp_github_token="ghp_default_token",
            mcp_readonly=True,
        )
    )

    default_headers = client._build_headers(auth_token=None, readonly=True)
    assert default_headers["Authorization"] == "Bearer ghp_default_token"
    assert default_headers["X-MCP-Readonly"] == "true"

    override_headers = client._build_headers(auth_token="gho_user_oauth_token", readonly=False)
    assert override_headers["Authorization"] == "Bearer gho_user_oauth_token"
    assert "X-MCP-Readonly" not in override_headers


def test_parse_streamable_http_text_and_resource_blocks() -> None:
    sse = (
        "event: message\n"
        'data: {"jsonrpc":"2.0","id":1,"result":{"content":['
        '{"type":"text","text":"successfully downloaded text file (SHA: abc123)"},'
        '{"type":"resource","resource":{"uri":"repo://octocat/Hello-World/contents/README.md","text":"# Hello World"}}'
        "]}}\n"
    )
    extracted = HTTPMCPClient._parse_tool_call_response(sse)
    assert "successfully downloaded text file" in extracted
    assert "repo://octocat/Hello-World/contents/README.md" in extracted
    assert "# Hello World" in extracted
