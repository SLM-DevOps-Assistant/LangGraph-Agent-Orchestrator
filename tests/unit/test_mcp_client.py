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


@pytest.mark.asyncio
async def test_sandbox_tools_route_to_sandbox_server() -> None:
    from unittest.mock import AsyncMock, MagicMock, patch

    client = HTTPMCPClient(
        Settings(
            mcp_server_url="http://github-mcp:8082",
            sandbox_mcp_url="http://sandbox-mcp:8083",
        )
    )

    fake_resp = MagicMock()
    fake_resp.raise_for_status.return_value = None
    fake_resp.json.return_value = {
        "success": True,
        "tool_name": "run_static_analysis",
        "result": {"complexity": {"max_ccn": 5}},
    }

    mock_http = AsyncMock()
    mock_http.post.return_value = fake_resp
    mock_http.__aenter__.return_value = mock_http

    with patch("app.infrastructure.mcp_client.httpx.AsyncClient", return_value=mock_http):
        out = await client.execute_tool(
            "run_static_analysis",
            {"repo_url": "https://github.com/octocat/Hello-World"},
            allowed_tools={"run_static_analysis"},
            agent_name="code_analyst",
            auth_token="gho_user_token",
        )

    assert '"max_ccn": 5' in out
    called_url = mock_http.post.call_args.args[0]
    called_headers = mock_http.post.call_args.kwargs["headers"]
    assert called_url == "http://sandbox-mcp:8083/tools/execute"
    assert called_headers["Authorization"] == "Bearer gho_user_token"


@pytest.mark.asyncio
async def test_mcp_client_strips_null_arguments_before_sending() -> None:
    from unittest.mock import AsyncMock, MagicMock, patch

    client = HTTPMCPClient(Settings(mcp_server_url="http://github-mcp:8082"))
    fake_resp = MagicMock()
    fake_resp.raise_for_status.return_value = None
    fake_resp.headers = {"content-type": "application/json"}
    fake_resp.text = '{"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": "ok"}]}}'

    mock_http = AsyncMock()
    mock_http.post.return_value = fake_resp
    mock_http.__aenter__.return_value = mock_http

    with patch("app.infrastructure.mcp_client.httpx.AsyncClient", return_value=mock_http):
        await client.execute_tool(
            "get_repository_tree",
            {"owner": "estate-rental-platform", "repo": "config-service-rental-estate", "tree_sha": None},
            allowed_tools={"get_repository_tree"},
            agent_name="documentation_agent",
        )

    sent_payload = mock_http.post.call_args.kwargs["json"]
    assert sent_payload["params"]["arguments"] == {
        "owner": "estate-rental-platform",
        "repo": "config-service-rental-estate",
    }
