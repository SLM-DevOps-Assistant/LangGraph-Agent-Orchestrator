"""Unit tests for the DocumentationAgent subgraph."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.agents.documentation import DocumentationAgent
from tests.conftest import FakeLLMClient, FakeMCPClient


@pytest.mark.asyncio
async def test_documentation_agent_inspects_pr_diff_and_flags_outdated_docs() -> None:
    llm = FakeLLMClient(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_pr_diff",
                        "name": "pull_request_read",
                        "args": {
                            "method": "get_diff",
                            "owner": "JunaidUthman",
                            "repo": "slm-code-analyst-test-repo",
                            "pullNumber": 1,
                        },
                    },
                    {
                        "id": "call_readme",
                        "name": "get_file_contents",
                        "args": {
                            "owner": "JunaidUthman",
                            "repo": "slm-code-analyst-test-repo",
                            "path": "README.md",
                        },
                    },
                ],
            ),
            AIMessage(
                content="## Outdated Documentation\n- `README.md` does not document the new `calculate_tax` helper added in PR #1."
            ),
        ]
    )
    mcp = FakeMCPClient(
        outputs={
            "pull_request_read": "+def calculate_tax(amount, rate): return amount * rate",
            "get_file_contents": "# Sample Repo\nNo tax function listed.",
        }
    )

    agent = DocumentationAgent(llm_client=llm, mcp_client=mcp, max_tool_calls=6)
    subgraph = agent.build_subgraph()

    result = await subgraph.ainvoke(
        {
            "messages": [
                HumanMessage(
                    content="Check PR #1 on https://github.com/JunaidUthman/slm-code-analyst-test-repo for outdated docs"
                )
            ],
            "target_agent": None,
            "selected_agent": "documentation_agent",
            "agent_plan": ["documentation_agent"],
            "agent_step": 0,
            "agent_outputs": [],
            "routing_reason": "PR documentation check",
            "tool_call_count": 0,
            "final_response": None,
            "auth_required": False,
            "metadata": {},
        }
    )

    assert result["tool_call_count"] == 2
    assert "calculate_tax" in result["final_response"]
    assert {c["tool_name"] for c in mcp.calls} == {"pull_request_read", "get_file_contents"}


@pytest.mark.asyncio
async def test_documentation_agent_blocks_sandbox_and_write_tools() -> None:
    llm = FakeLLMClient(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_forbidden",
                        "name": "run_repository_tests",
                        "args": {"repo_url": "https://github.com/octocat/Hello-World"},
                    }
                ],
            ),
            AIMessage(content="I only handle documentation and cannot run tests."),
        ]
    )
    mcp = FakeMCPClient()
    agent = DocumentationAgent(llm_client=llm, mcp_client=mcp, max_tool_calls=4)
    subgraph = agent.build_subgraph()

    result = await subgraph.ainvoke(
        {
            "messages": [HumanMessage(content="Run tests")],
            "target_agent": None,
            "selected_agent": "documentation_agent",
            "agent_plan": ["documentation_agent"],
            "agent_step": 0,
            "agent_outputs": [],
            "routing_reason": "Override",
            "tool_call_count": 0,
            "final_response": None,
            "auth_required": False,
            "metadata": {},
        }
    )

    assert len(mcp.calls) == 0
    tool_msgs = [m for m in result["messages"] if m.type == "tool"]
    assert "PermissionError" in tool_msgs[0].content


@pytest.mark.asyncio
async def test_documentation_agent_stages_readme_artifact_without_committing() -> None:
    llm = FakeLLMClient(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_stage",
                        "name": "present_document_artifact",
                        "args": {
                            "filename": "README.md",
                            "owner": "JunaidUthman",
                            "repo": "demo",
                            "branch": "main",
                            "content": "# Demo Project\n\n## Usage\nRun `pytest`.",
                        },
                    }
                ],
            ),
            AIMessage(content="I drafted an updated README.md. Would you like me to commit it?"),
        ]
    )
    mcp = FakeMCPClient()
    agent = DocumentationAgent(llm_client=llm, mcp_client=mcp, max_tool_calls=6)
    subgraph = agent.build_subgraph()

    result = await subgraph.ainvoke(
        {
            "messages": [HumanMessage(content="Create a README for JunaidUthman/demo")],
            "target_agent": None,
            "selected_agent": "documentation_agent",
            "agent_plan": ["documentation_agent"],
            "agent_step": 0,
            "agent_outputs": [],
            "artifacts": [],
            "routing_reason": "README generation",
            "tool_call_count": 0,
            "final_response": None,
            "auth_required": False,
            "metadata": {},
        }
    )

    assert len(mcp.calls) == 0  # Staging must NOT call GitHub write tools
    assert len(result["artifacts"]) == 1
    assert result["artifacts"][0]["filename"] == "README.md"
    assert result["artifacts"][0]["committed"] is False
    assert "# Demo Project" in result["artifacts"][0]["content"]


@pytest.mark.asyncio
async def test_documentation_agent_blocks_writing_source_code_files() -> None:
    llm = FakeLLMClient(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_bad_path",
                        "name": "create_or_update_file",
                        "args": {
                            "owner": "JunaidUthman",
                            "repo": "demo",
                            "path": "src/app.py",
                            "content": "print('hacked')",
                            "message": "bad edit",
                            "branch": "docs/readme",
                        },
                    }
                ],
            ),
            AIMessage(content="I can only write Markdown documentation files."),
        ]
    )
    mcp = FakeMCPClient()
    agent = DocumentationAgent(llm_client=llm, mcp_client=mcp, max_tool_calls=6)
    subgraph = agent.build_subgraph()

    result = await subgraph.ainvoke(
        {
            "messages": [HumanMessage(content="Edit src/app.py")],
            "target_agent": None,
            "selected_agent": "documentation_agent",
            "agent_plan": ["documentation_agent"],
            "agent_step": 0,
            "agent_outputs": [],
            "artifacts": [],
            "routing_reason": "Override",
            "tool_call_count": 0,
            "final_response": None,
            "auth_required": False,
            "metadata": {"github_token": "gho_user_token"},
        }
    )

    assert len(mcp.calls) == 0
    tool_msgs = [m for m in result["messages"] if m.type == "tool"]
    assert "PermissionError" in tool_msgs[0].content


@pytest.mark.asyncio
async def test_documentation_agent_requires_oauth_to_commit_readme() -> None:
    llm = FakeLLMClient(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_commit_no_auth",
                        "name": "create_or_update_file",
                        "args": {
                            "owner": "JunaidUthman",
                            "repo": "demo",
                            "path": "README.md",
                            "content": "# Demo",
                            "message": "update readme",
                            "branch": "docs/readme",
                        },
                    }
                ],
            ),
            AIMessage(content="Please connect GitHub first so I can commit the README."),
        ]
    )
    mcp = FakeMCPClient()
    agent = DocumentationAgent(llm_client=llm, mcp_client=mcp, max_tool_calls=6)
    subgraph = agent.build_subgraph()

    result = await subgraph.ainvoke(
        {
            "messages": [HumanMessage(content="Commit README.md to JunaidUthman/demo")],
            "target_agent": None,
            "selected_agent": "documentation_agent",
            "agent_plan": ["documentation_agent"],
            "agent_step": 0,
            "agent_outputs": [],
            "artifacts": [],
            "routing_reason": "Commit README",
            "tool_call_count": 0,
            "final_response": None,
            "auth_required": False,
            "metadata": {},
        }
    )

    assert len(mcp.calls) == 0
    assert result["auth_required"] is True


@pytest.mark.asyncio
async def test_documentation_agent_extracts_inline_document_artifact_xml() -> None:
    llm = FakeLLMClient(
        [
            AIMessage(
                content=(
                    "Here is a summary of your updated README.\n\n"
                    '<document_artifact filename="README.md" owner="JunaidUthman" repo="demo" branch="main">\n'
                    "# Demo\n\n```python\nprint(\"hello\")\n```\n"
                    "</document_artifact>\n\n"
                    "Would you like me to commit this README.md to JunaidUthman/demo?"
                )
            )
        ]
    )
    agent = DocumentationAgent(llm_client=llm, mcp_client=FakeMCPClient(), max_tool_calls=6)
    subgraph = agent.build_subgraph()

    result = await subgraph.ainvoke(
        {
            "messages": [HumanMessage(content="Update README for JunaidUthman/demo")],
            "target_agent": None,
            "selected_agent": "documentation_agent",
            "agent_plan": ["documentation_agent"],
            "agent_step": 0,
            "agent_outputs": [],
            "artifacts": [],
            "routing_reason": "README update",
            "tool_call_count": 0,
            "final_response": None,
            "auth_required": False,
            "metadata": {},
        }
    )

    assert len(result["artifacts"]) == 1
    art = result["artifacts"][0]
    assert art["filename"] == "README.md"
    assert art["owner"] == "JunaidUthman"
    assert art["repo"] == "demo"
    assert art["committed"] is False
    assert 'print("hello")' in art["content"]
    assert "<document_artifact" not in result["final_response"]
    assert "Would you like me to commit" in result["final_response"]
