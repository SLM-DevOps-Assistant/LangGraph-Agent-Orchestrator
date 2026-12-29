"""Unit tests for the TestDebuggerAgent subgraph and path safety guards."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.agents.test_debugger import TestDebuggerAgent
from app.agents.test_debugger.tools import is_allowed_code_or_test_path
from tests.conftest import FakeLLMClient, FakeMCPClient


def test_allowed_code_and_test_paths_block_sensitive_targets() -> None:
    assert is_allowed_code_or_test_path("src/app.py") is True
    assert is_allowed_code_or_test_path("tests/test_app.py") is True
    assert is_allowed_code_or_test_path("pkg/math_test.go") is True
    assert is_allowed_code_or_test_path("src/utils.test.ts") is True

    assert is_allowed_code_or_test_path("../escape.py") is False
    assert is_allowed_code_or_test_path("/etc/passwd") is False
    assert is_allowed_code_or_test_path(".git/config") is False
    assert is_allowed_code_or_test_path(".github/workflows/ci.yml") is False
    assert is_allowed_code_or_test_path(".env") is False
    assert is_allowed_code_or_test_path(".env.production") is False
    assert is_allowed_code_or_test_path("certs/private.pem") is False
    assert is_allowed_code_or_test_path("keys/server.key") is False


@pytest.mark.asyncio
async def test_test_debugger_runs_baseline_verifies_patch_and_emits_code_artifacts() -> None:
    llm = FakeLLMClient(
        [
            # 1. Run baseline tests with coverage
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_baseline",
                        "name": "run_repository_tests",
                        "args": {
                            "repo_url": "https://github.com/JunaidUthman/demo",
                            "with_coverage": True,
                        },
                    }
                ],
            ),
            # 2. Verify proposed fix + regression test in sandbox
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_verify",
                        "name": "verify_patch_and_tests",
                        "args": {
                            "repo_url": "https://github.com/JunaidUthman/demo",
                            "with_coverage": True,
                            "files": [
                                {
                                    "path": "src/app.py",
                                    "content": "def apply_discount(p, d):\n    return p * (1 - d / 100.0)\n",
                                },
                                {
                                    "path": "tests/test_app.py",
                                    "content": "from src.app import apply_discount\n\ndef test_discount():\n    assert apply_discount(100, 20) == 80\n",
                                },
                            ],
                        },
                    }
                ],
            ),
            # 3. Final response with inline verified code artifacts (no auto-commit)
            AIMessage(
                content=(
                    "Baseline failed (3 passed, 1 failed, 62% coverage). After patching `src/app.py` "
                    "and expanding `tests/test_app.py`, all 5 tests pass with 98% coverage.\n\n"
                    '<document_artifact filename="src/app.py" language="python" owner="JunaidUthman" repo="demo" branch="fix/discount-and-tests">\n'
                    "def apply_discount(p, d):\n"
                    "    return p * (1 - d / 100.0)\n"
                    "</document_artifact>\n\n"
                    '<document_artifact filename="tests/test_app.py" owner="JunaidUthman" repo="demo" branch="fix/discount-and-tests">\n'
                    "from src.app import apply_discount\n\n"
                    "def test_discount():\n"
                    "    assert apply_discount(100, 20) == 80\n"
                    "</document_artifact>\n\n"
                    "Would you like me to commit these verified changes and open a Pull Request?"
                )
            ),
        ]
    )
    mcp = FakeMCPClient(
        outputs={
            "run_repository_tests": '{"status": "failed", "passed": false, "coverage": {"percent_covered": 62.0}}',
            "verify_patch_and_tests": '{"status": "passed", "passed": true, "coverage": {"percent_covered": 98.0}}',
        }
    )

    agent = TestDebuggerAgent(llm_client=llm, mcp_client=mcp, max_tool_calls=12)
    subgraph = agent.build_subgraph()

    result = await subgraph.ainvoke(
        {
            "messages": [
                HumanMessage(
                    content="Debug failing tests and add regression tests for https://github.com/JunaidUthman/demo"
                )
            ],
            "target_agent": None,
            "selected_agent": "test_debug_agent",
            "agent_plan": ["test_debug_agent"],
            "agent_step": 0,
            "agent_outputs": [],
            "artifacts": [],
            "routing_reason": "Test debugging",
            "tool_call_count": 0,
            "final_response": None,
            "auth_required": False,
            "metadata": {},
        }
    )

    assert result["tool_call_count"] == 2
    assert [c["tool_name"] for c in mcp.calls] == [
        "run_repository_tests",
        "verify_patch_and_tests",
    ]
    assert len(result["artifacts"]) == 2
    by_file = {a["filename"]: a for a in result["artifacts"]}
    assert by_file["src/app.py"]["language"] == "python"
    assert by_file["src/app.py"]["committed"] is False
    assert by_file["tests/test_app.py"]["language"] == "python"
    assert "<document_artifact" not in result["final_response"]
    assert "98% coverage" in result["final_response"]


@pytest.mark.asyncio
async def test_test_debugger_blocks_workflow_file_write_and_enforces_oauth() -> None:
    # 1. OAuth required when pushing files without token
    llm_no_auth = FakeLLMClient(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_push_no_auth",
                        "name": "push_files",
                        "args": {
                            "owner": "JunaidUthman",
                            "repo": "demo",
                            "branch": "test/add-tests",
                            "message": "add tests",
                            "files": [{"path": "tests/test_a.py", "content": "def test_ok(): assert True"}],
                        },
                    }
                ],
            ),
            AIMessage(content="Please connect GitHub first."),
        ]
    )
    mcp_no_auth = FakeMCPClient()
    agent_no_auth = TestDebuggerAgent(llm_client=llm_no_auth, mcp_client=mcp_no_auth)
    res_no_auth = await agent_no_auth.build_subgraph().ainvoke(
        {
            "messages": [HumanMessage(content="Commit tests")],
            "target_agent": None,
            "selected_agent": "test_debug_agent",
            "agent_plan": ["test_debug_agent"],
            "agent_step": 0,
            "agent_outputs": [],
            "artifacts": [],
            "routing_reason": "Commit",
            "tool_call_count": 0,
            "final_response": None,
            "auth_required": False,
            "metadata": {},
        }
    )
    assert len(mcp_no_auth.calls) == 0
    assert res_no_auth["auth_required"] is True

    # 2. Protected workflow path blocked even when authenticated
    llm_bad_path = FakeLLMClient(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_push_ci",
                        "name": "push_files",
                        "args": {
                            "owner": "JunaidUthman",
                            "repo": "demo",
                            "branch": "test/hack",
                            "message": "edit ci",
                            "files": [
                                {"path": ".github/workflows/ci.yml", "content": "name: hacked"}
                            ],
                        },
                    }
                ],
            ),
            AIMessage(content="Cannot modify GitHub Actions workflow files."),
        ]
    )
    mcp_bad_path = FakeMCPClient()
    agent_bad_path = TestDebuggerAgent(llm_client=llm_bad_path, mcp_client=mcp_bad_path)
    res_bad_path = await agent_bad_path.build_subgraph().ainvoke(
        {
            "messages": [HumanMessage(content="Edit CI")],
            "target_agent": None,
            "selected_agent": "test_debug_agent",
            "agent_plan": ["test_debug_agent"],
            "agent_step": 0,
            "agent_outputs": [],
            "artifacts": [],
            "routing_reason": "Commit",
            "tool_call_count": 0,
            "final_response": None,
            "auth_required": False,
            "metadata": {"github_token": "gho_user_token"},
        }
    )
    assert len(mcp_bad_path.calls) == 0
    tool_msgs = [m for m in res_bad_path["messages"] if m.type == "tool"]
    assert "PermissionError" in tool_msgs[0].content


@pytest.mark.asyncio
async def test_test_debugger_commits_atomically_and_attaches_pr_url_to_artifacts() -> None:
    llm = FakeLLMClient(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_br",
                        "name": "create_branch",
                        "args": {
                            "owner": "JunaidUthman",
                            "repo": "demo",
                            "branch": "fix/discount",
                            "from_branch": "main",
                        },
                    },
                    {
                        "id": "call_push",
                        "name": "push_files",
                        "args": {
                            "owner": "JunaidUthman",
                            "repo": "demo",
                            "branch": "fix/discount",
                            "message": "fix discount calculation and add regression test",
                            "files": [
                                {"path": "src/app.py", "content": "def apply_discount(p, d): return p * (1 - d/100)"},
                                {"path": "tests/test_app.py", "content": "def test_ok(): assert True"},
                            ],
                        },
                    },
                    {
                        "id": "call_pr",
                        "name": "create_pull_request",
                        "args": {
                            "owner": "JunaidUthman",
                            "repo": "demo",
                            "title": "Fix discount bug and add regression test",
                            "head": "fix/discount",
                            "base": "main",
                        },
                    },
                ],
            ),
            AIMessage(content="Opened PR #5 with the verified fix and regression test."),
        ]
    )
    mcp = FakeMCPClient(
        outputs={
            "create_branch": '{"ref": "refs/heads/fix/discount"}',
            "push_files": '{"commit": {"html_url": "https://github.com/JunaidUthman/demo/commit/def456"}}',
            "create_pull_request": '{"html_url": "https://github.com/JunaidUthman/demo/pull/5"}',
        }
    )
    agent = TestDebuggerAgent(llm_client=llm, mcp_client=mcp)
    result = await agent.build_subgraph().ainvoke(
        {
            "messages": [HumanMessage(content="Fix the bug and open a PR")],
            "target_agent": None,
            "selected_agent": "test_debug_agent",
            "agent_plan": ["test_debug_agent"],
            "agent_step": 0,
            "agent_outputs": [],
            "artifacts": [],
            "routing_reason": "Fix and PR",
            "tool_call_count": 0,
            "final_response": None,
            "auth_required": False,
            "metadata": {"github_token": "gho_live_token"},
        }
    )

    assert [c["tool_name"] for c in mcp.calls] == [
        "create_branch",
        "push_files",
        "create_pull_request",
    ]
    assert all(c["readonly"] is False for c in mcp.calls)
    assert len(result["artifacts"]) == 2
    assert all(a["committed"] is True for a in result["artifacts"])
    assert all(a["pr_url"] == "https://github.com/JunaidUthman/demo/pull/5" for a in result["artifacts"])
