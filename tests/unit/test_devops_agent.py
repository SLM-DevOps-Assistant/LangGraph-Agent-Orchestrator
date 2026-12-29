"""Unit tests for the DevOpsAgent subgraph and least-privilege DevOps path guards."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.agents.devops import DevOpsAgent
from app.agents.devops.tools import is_allowed_devops_path
from tests.conftest import FakeLLMClient, FakeMCPClient


def test_devops_path_guard_enforces_infra_only_writes() -> None:
    for ok_path in (
        "Dockerfile",
        "Dockerfile.prod",
        ".dockerignore",
        "docker-compose.yml",
        "compose.prod.yaml",
        ".github/workflows/ci.yml",
        "k8s/deployment.yaml",
        "deploy/nginx.conf",
        ".env.example",
        "Makefile",
    ):
        assert is_allowed_devops_path(ok_path) is True, ok_path

    for bad_path in (
        "src/app.py",
        "src/main/java/com/example/App.java",
        "tests/test_app.py",
        ".env",
        ".env.local",
        ".env.production",
        "keys/id_rsa",
        "certs/server.pem",
        ".git/config",
        "../Dockerfile",
        "/etc/passwd",
    ):
        assert is_allowed_devops_path(bad_path) is False, bad_path


@pytest.mark.asyncio
async def test_devops_agent_validates_configs_in_sandbox_and_emits_artifacts() -> None:
    llm = FakeLLMClient(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_validate",
                        "name": "validate_devops_configs",
                        "args": {
                            "repo_url": "https://github.com/JunaidUthman/demo",
                            "files": [
                                {
                                    "path": "Dockerfile",
                                    "content": "FROM python:3.12-slim\nUSER appuser\n",
                                },
                                {
                                    "path": ".github/workflows/ci.yml",
                                    "content": "name: CI\non: push\npermissions:\n  contents: read\n",
                                },
                            ],
                        },
                    }
                ],
            ),
            AIMessage(
                content=(
                    "Validated both files with hadolint, actionlint, and Semgrep IaC (0 errors).\n\n"
                    '<document_artifact filename="Dockerfile" owner="JunaidUthman" repo="demo" branch="devops/add-docker-and-ci">\n'
                    "FROM python:3.12-slim\nUSER appuser\n"
                    "</document_artifact>\n\n"
                    '<document_artifact filename=".github/workflows/ci.yml" owner="JunaidUthman" repo="demo" branch="devops/add-docker-and-ci">\n'
                    "name: CI\non: push\npermissions:\n  contents: read\n"
                    "</document_artifact>\n\n"
                    "Would you like me to commit these validated DevOps configs and open a PR?"
                )
            ),
        ]
    )
    mcp = FakeMCPClient(
        outputs={
            "validate_devops_configs": '{"status": "passed", "valid": true, "errors_count": 0, "warnings_count": 0}'
        }
    )

    agent = DevOpsAgent(llm_client=llm, mcp_client=mcp)
    result = await agent.build_subgraph().ainvoke(
        {
            "messages": [
                HumanMessage(content="Create a Dockerfile and CI pipeline for JunaidUthman/demo")
            ],
            "target_agent": None,
            "selected_agent": "devops_agent",
            "agent_plan": ["devops_agent"],
            "agent_step": 0,
            "agent_outputs": [],
            "artifacts": [],
            "routing_reason": "DevOps setup",
            "tool_call_count": 0,
            "final_response": None,
            "auth_required": False,
            "metadata": {},
        }
    )

    assert result["tool_call_count"] == 1
    assert mcp.calls[0]["tool_name"] == "validate_devops_configs"
    assert len(result["artifacts"]) == 2
    by_name = {a["filename"]: a for a in result["artifacts"]}
    assert by_name["Dockerfile"]["language"] == "dockerfile"
    assert by_name[".github/workflows/ci.yml"]["language"] == "yaml"
    assert all(a["committed"] is False for a in result["artifacts"])
    assert "<document_artifact" not in result["final_response"]


@pytest.mark.asyncio
async def test_devops_agent_blocks_app_source_writes_and_requires_oauth() -> None:
    # 1. Blocks writing application source code even with OAuth token
    llm_src = FakeLLMClient(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_bad_src",
                        "name": "push_files",
                        "args": {
                            "owner": "JunaidUthman",
                            "repo": "demo",
                            "branch": "devops/bad",
                            "message": "edit app",
                            "files": [{"path": "src/app.py", "content": "print('nope')"}],
                        },
                    }
                ],
            ),
            AIMessage(content="I can only write DevOps/CI/Deployment files."),
        ]
    )
    mcp_src = FakeMCPClient()
    res_src = await DevOpsAgent(llm_client=llm_src, mcp_client=mcp_src).build_subgraph().ainvoke(
        {
            "messages": [HumanMessage(content="Modify src/app.py")],
            "target_agent": None,
            "selected_agent": "devops_agent",
            "agent_plan": ["devops_agent"],
            "agent_step": 0,
            "agent_outputs": [],
            "artifacts": [],
            "routing_reason": "Override",
            "tool_call_count": 0,
            "final_response": None,
            "auth_required": False,
            "metadata": {"github_token": "gho_live_token"},
        }
    )
    assert len(mcp_src.calls) == 0
    tool_msgs = [m for m in res_src["messages"] if m.type == "tool"]
    assert "PermissionError" in tool_msgs[0].content

    # 2. Enforces OAuth before committing workflow files
    llm_no_auth = FakeLLMClient(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_no_auth",
                        "name": "create_branch",
                        "args": {
                            "owner": "JunaidUthman",
                            "repo": "demo",
                            "branch": "devops/ci",
                        },
                    }
                ],
            ),
            AIMessage(content="Please connect GitHub first."),
        ]
    )
    mcp_no_auth = FakeMCPClient()
    res_no_auth = (
        await DevOpsAgent(llm_client=llm_no_auth, mcp_client=mcp_no_auth)
        .build_subgraph()
        .ainvoke(
            {
                "messages": [HumanMessage(content="Commit CI")],
                "target_agent": None,
                "selected_agent": "devops_agent",
                "agent_plan": ["devops_agent"],
                "agent_step": 0,
                "agent_outputs": [],
                "artifacts": [],
                "routing_reason": "Commit CI",
                "tool_call_count": 0,
                "final_response": None,
                "auth_required": False,
                "metadata": {},
            }
        )
    )
    assert len(mcp_no_auth.calls) == 0
    assert res_no_auth["auth_required"] is True
