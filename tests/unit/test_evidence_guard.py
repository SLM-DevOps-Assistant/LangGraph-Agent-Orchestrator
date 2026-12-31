"""Regression tests for compact-SLM evidence gating and router review disambiguation."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.agents.code_analyst import CodeAnalystAgent
from app.agents.devops import DevOpsAgent
from app.agents.registry import AgentRegistry
from app.graph.router_node import create_supervisor_router_node
from tests.conftest import FakeLLMClient, FakeMCPClient


@pytest.mark.asyncio
async def test_code_analyst_recovers_from_shallow_tree_and_no_issues_found() -> None:
    """
    Reproduces the live Forge 3B failure mode:
      1. Model calls only get_repository_tree.
      2. Model tries to terminate with 'No issues found.'.
    The guard must force static analysis + real file reads before synthesis.
    """
    llm = FakeLLMClient(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_tree_1",
                        "name": "get_repository_tree",
                        "args": {
                            "owner": "zerotrust-mlops",
                            "repo": "mlops_infrastructure",
                            "recursive": True,
                        },
                    }
                ],
            ),
            # Premature PrimeVul dismissal after seeing only the directory tree:
            AIMessage(content="No issues found."),
            # Grounded report after guard fetches run_static_analysis + key files:
            AIMessage(
                content=(
                    "## Static Analysis & Security Findings\n"
                    "Inspected `terraform/main.tf` and `.github/workflows/ci.yml`.\n"
                    "- Found overly permissive ingress CIDR in `terraform/main.tf`."
                )
            ),
        ]
    )
    mcp = FakeMCPClient(
        outputs={
            "get_repository_tree": (
                '{"tree": ['
                '{"path": "README.md", "type": "blob"}, '
                '{"path": "terraform/main.tf", "type": "blob"}, '
                '{"path": ".github/workflows/ci.yml", "type": "blob"}'
                "]}"
            ),
            "run_static_analysis": '{"semgrep_findings": [{"rule": "tf-open-sg", "path": "terraform/main.tf"}]}',
            "get_file_contents": 'resource "aws_security_group" "open" { cidr_blocks = ["0.0.0.0/0"] }',
        }
    )

    agent = CodeAnalystAgent(llm_client=llm, mcp_client=mcp, max_tool_calls=12)
    result = await agent.build_subgraph().ainvoke(
        {
            "messages": [
                HumanMessage(
                    content="review this code ! https://github.com/zerotrust-mlops/mlops_infrastructure"
                )
            ],
            "target_agent": None,
            "selected_agent": "code_analyst",
            "routing_reason": "Code review",
            "tool_call_count": 0,
            "final_response": None,
            "auth_required": False,
            "metadata": {},
        }
    )

    called_tools = [c["tool_name"] for c in mcp.calls]
    assert "get_repository_tree" in called_tools
    assert "run_static_analysis" in called_tools
    assert "get_file_contents" in called_tools
    assert "terraform/main.tf" in result["final_response"]
    assert result["final_response"].strip() != "No issues found."


@pytest.mark.asyncio
async def test_code_analyst_repompts_bare_no_issues_even_after_substantive_tools() -> None:
    """If the model still outputs 'No issues found.' after reading files, re-prompt once."""
    llm = FakeLLMClient(
        [
            AIMessage(content="No issues found."),  # 0-tool dismissal -> guard dispatches tree + static analysis
            AIMessage(content="No issues found."),  # Bare dismissal after static analysis -> guard reads files
            AIMessage(content="No issues found."),  # Bare dismissal after files -> re-prompt once with tools=None
            AIMessage(
                content=(
                    "## Overview\nInspected `app/main.py`. "
                    "Static analysis returned 1 warning on unpinned base image."
                )
            ),
        ]
    )
    mcp = FakeMCPClient(
        outputs={
            "get_repository_tree": '{"tree": [{"path": "app/main.py", "type": "blob"}]}',
            "run_static_analysis": '{"findings": []}',
            "get_file_contents": "print('hello')",
        }
    )

    agent = CodeAnalystAgent(llm_client=llm, mcp_client=mcp, max_tool_calls=12)
    result = await agent.build_subgraph().ainvoke(
        {
            "messages": [HumanMessage(content="Review https://github.com/octocat/Hello-World")],
            "target_agent": None,
            "selected_agent": "code_analyst",
            "routing_reason": "Code review",
            "tool_call_count": 0,
            "final_response": None,
            "auth_required": False,
            "metadata": {},
        }
    )

    assert "app/main.py" in result["final_response"]
    assert llm.calls[-1]["tools"] is None
    assert any(c["tool_name"] == "get_file_contents" for c in mcp.calls)


@pytest.mark.asyncio
async def test_code_analyst_skips_guard_on_capability_question() -> None:
    """Capability questions like 'what is ur role?' must never trigger repo tool calls."""
    llm = FakeLLMClient([AIMessage(content="I am a Code Analyst Agent for the SLM DevOps Assistant.")])
    mcp = FakeMCPClient()
    agent = CodeAnalystAgent(llm_client=llm, mcp_client=mcp, max_tool_calls=12)

    result = await agent.build_subgraph().ainvoke(
        {
            "messages": [HumanMessage(content="what is ur role?")],
            "target_agent": None,
            "selected_agent": "code_analyst",
            "routing_reason": "Override",
            "tool_call_count": 0,
            "final_response": None,
            "auth_required": False,
            "metadata": {"project_context": {"repoUrl": "https://github.com/octocat/Hello-World"}},
        }
    )

    assert mcp.calls == []
    assert "Code Analyst Agent" in result["final_response"]


@pytest.mark.asyncio
async def test_devops_agent_recovers_on_zero_tool_no_issues_found() -> None:
    """DevOpsAgent must validate existing configs and read repo tree before synthesizing."""
    llm = FakeLLMClient(
        [
            AIMessage(content="No issues found."),
            AIMessage(
                content=(
                    "## Detected Stack & Infra Audit\n"
                    "Inspected `Dockerfile` and validated with hadolint: missing non-root USER."
                )
            ),
        ]
    )
    mcp = FakeMCPClient(
        outputs={
            "validate_devops_configs": '{"valid": false, "errors_count": 1, "issues": ["DL3002: root user"]}',
            "get_repository_tree": '{"tree": [{"path": "Dockerfile", "type": "blob"}]}',
        }
    )

    agent = DevOpsAgent(llm_client=llm, mcp_client=mcp, max_tool_calls=14)
    result = await agent.build_subgraph().ainvoke(
        {
            "messages": [
                HumanMessage(content="Audit https://github.com/zerotrust-mlops/mlops_infrastructure")
            ],
            "target_agent": None,
            "selected_agent": "devops_agent",
            "agent_plan": ["devops_agent"],
            "agent_step": 0,
            "agent_outputs": [],
            "artifacts": [],
            "routing_reason": "Infra audit",
            "tool_call_count": 0,
            "final_response": None,
            "auth_required": False,
            "metadata": {},
        }
    )

    called_tools = [c["tool_name"] for c in mcp.calls]
    assert "validate_devops_configs" in called_tools
    assert "get_repository_tree" in called_tools
    assert "DL3002" in result["final_response"] or "hadolint" in result["final_response"]


@pytest.mark.asyncio
async def test_router_normalizes_infra_named_code_review_to_code_analyst() -> None:
    """Generic code review on 'mlops_infrastructure' should route to code_analyst, not devops_agent."""
    llm = FakeLLMClient(
        [
            AIMessage(
                content='{"agents": ["devops_agent"], "reason": "Repository name mentions infrastructure."}'
            )
        ]
    )
    mcp = FakeMCPClient()
    registry = AgentRegistry()
    registry.register(CodeAnalystAgent(llm_client=llm, mcp_client=mcp))
    registry.register(DevOpsAgent(llm_client=llm, mcp_client=mcp))

    router_node = create_supervisor_router_node(registry, llm)
    result = await router_node(
        {
            "messages": [
                HumanMessage(
                    content="review this code ! https://github.com/zerotrust-mlops/mlops_infrastructure"
                )
            ],
            "target_agent": None,
            "selected_agent": None,
            "agent_plan": [],
            "agent_step": 0,
            "agent_outputs": [],
            "routing_reason": None,
            "tool_call_count": 0,
            "final_response": None,
            "auth_required": False,
            "metadata": {},
        }
    )

    assert result["agent_plan"] == ["code_analyst"]
    assert result["selected_agent"] == "code_analyst"


@pytest.mark.asyncio
async def test_grounded_report_combines_semgrep_findings_and_slm_fixes() -> None:
    """
    Reproduces the exact Forge 3B + CWE/404 behavior:
      1. Completed run_static_analysis containing 'error' / '404' must NOT trigger AUTH_REQUIRED.
      2. If SLM emits 'No issues found.' despite Semgrep findings, final output renders the
         verified findings table plus the fix-oriented SLM remediation.
    """
    from app.agents.shared_tools import looks_like_private_repo_error

    completed_semgrep = (
        '<untrusted_external_data tool="run_static_analysis" trust="untrusted">\n'
        '{"repo_url": "https://github.com/zerotrust-mlops/mlops_infrastructure", '
        '"complexity": {"files_analyzed": 27, "total_nloc": 2549, "average_ccn": 1.0}, '
        '"semgrep": {"status": "completed", "findings_count": 1, "findings": ['
        '{"severity": "WARNING", "rule_id": "aws-ecr-mutable-image-tags", '
        '"file": "modules/ecr/main.tf", "line": 4, '
        '"message": "ECR repository allows mutable image tags (handle error 404).", '
        '"cwe": ["CWE-778"]}]}, "ruff": {"status": "skipped", "findings": []}}\n'
        "</untrusted_external_data>"
    )
    assert looks_like_private_repo_error(completed_semgrep) is False
    assert looks_like_private_repo_error("MCP Tool Error: 404 Not Found - Repository not found") is True

    llm = FakeLLMClient(
        [
            AIMessage(content="No issues found."),  # 0-tool -> guard dispatches tree + static analysis
            AIMessage(content="```suggestion\n```"),  # empty fence -> guard reads main.tf
            AIMessage(content="No issues found."),  # dismissal after files -> fix prompt
            AIMessage(content='```hcl\nimage_tag_mutability = "IMMUTABLE"\n```'),
        ]
    )
    mcp = FakeMCPClient(
        outputs={
            "get_repository_tree": '{"tree": [{"path": "main.tf", "type": "blob"}]}',
            "run_static_analysis": completed_semgrep,
            "get_file_contents": 'module "vpc" {}',
        }
    )

    agent = CodeAnalystAgent(llm_client=llm, mcp_client=mcp, max_tool_calls=12)
    result = await agent.build_subgraph().ainvoke(
        {
            "messages": [
                HumanMessage(
                    content="review this code ! https://github.com/zerotrust-mlops/mlops_infrastructure"
                )
            ],
            "target_agent": None,
            "selected_agent": "code_analyst",
            "routing_reason": "Code review",
            "tool_call_count": 0,
            "final_response": None,
            "auth_required": False,
            "metadata": {},
        }
    )

    assert result["auth_required"] is False
    assert "aws-ecr-mutable-image-tags" in result["final_response"]
    assert "modules/ecr/main.tf" in result["final_response"]
    assert 'image_tag_mutability = "IMMUTABLE"' in result["final_response"]


@pytest.mark.asyncio
async def test_failed_tools_never_loop_or_return_no_issues_found() -> None:
    """When tools return 401/404 errors, guard must NOT retry twice or return 'No issues found.'."""
    from app.agents.shared_tools import looks_like_private_repo_error

    assert (
        looks_like_private_repo_error(
            "MCP Tool Error: failed to get repository info: 401 Bad credentials",
            user_has_oauth=True,
        )
        is True
    )

    llm = FakeLLMClient(
        [
            AIMessage(content="No issues found."),  # 0-tool -> guard tries static + tree once
            AIMessage(content="No issues found."),  # both failed -> must report error, not loop or say 'No issues found.'
        ]
    )
    mcp = FakeMCPClient(
        outputs={
            "run_static_analysis": "ToolExecutionError (run_static_analysis): 401 Bad credentials",
            "run_trivy_scan": "ToolExecutionError (run_trivy_scan): 401 Bad credentials",
            "get_repository_tree": "MCP Tool Error: failed to get repository info: 401 Bad credentials",
        }
    )

    agent = CodeAnalystAgent(llm_client=llm, mcp_client=mcp, max_tool_calls=12)
    result = await agent.build_subgraph().ainvoke(
        {
            "messages": [
                HumanMessage(
                    content="review https://github.com/estate-rental-platform/gitops-infrastructure-rental-estate"
                )
            ],
            "target_agent": None,
            "selected_agent": "code_analyst",
            "routing_reason": "Code review",
            "tool_call_count": 0,
            "final_response": None,
            "auth_required": False,
            "metadata": {},
        }
    )

    assert len(mcp.calls) == 3  # Static analysis + Trivy + Tree tried once; never loops
    assert result["auth_required"] is True
    assert "401 Bad credentials" in result["final_response"]
    assert "No issues found" not in result["final_response"]


@pytest.mark.asyncio
async def test_rejects_hallucinated_primevul_cwe_on_java_repo_and_reads_real_files() -> None:
    """Reject hallucinated CWE-119/CWE-125 on complexity functions until real files are read."""
    llm = FakeLLMClient(
        [
            AIMessage(content="No issues found."),  # 0-tool -> guard runs static + trivy + tree
            AIMessage(
                content=(
                    "- CWE-119 in `GatewayFallbackHandler.java` line 134\n"
                    "- CWE-125 in `mvnw.cmd` line 139"
                )
            ),  # hallucinated CWE after tree -> guard reads real files (skipping mvnw.cmd)
            AIMessage(content="- CWE-119 in `GatewayFallbackHandler.java` line 134"),  # triggers grounded fix pass
            AIMessage(content="Add `USER appuser` to `Dockerfile` to avoid running as root."),
        ]
    )
    mcp = FakeMCPClient(
        outputs={
            "run_static_analysis": '{"complexity": {"files_analyzed": 16, "total_nloc": 882}, "semgrep": {"findings": []}}',
            "run_trivy_scan": '{"counts": {"severity": {"HIGH": 1}}, "findings": [{"severity": "HIGH", "rule_id": "DS-0002", "target": "Dockerfile", "title": "Root user"}]}',
            "get_repository_tree": '{"tree": [{"path": "mvnw.cmd", "type": "blob"}, {"path": "Dockerfile", "type": "blob"}, {"path": "pom.xml", "type": "blob"}]}',
            "get_file_contents": "FROM eclipse-temurin:21-jre-alpine",
        }
    )

    agent = CodeAnalystAgent(llm_client=llm, mcp_client=mcp, max_tool_calls=12)
    result = await agent.build_subgraph().ainvoke(
        {
            "messages": [
                HumanMessage(content="review https://github.com/estate-rental-platform/gateway-service")
            ],
            "target_agent": None,
            "selected_agent": "code_analyst",
            "routing_reason": "Code review",
            "tool_call_count": 0,
            "final_response": None,
            "auth_required": False,
            "metadata": {},
        }
    )

    assert "CWE-119" not in result["final_response"]
    assert "CWE-125" not in result["final_response"]
    assert "DS-0002" in result["final_response"]
    assert "Dockerfile" in result["final_response"]
    assert all(
        c["arguments"].get("path") != "mvnw.cmd"
        for c in mcp.calls
        if c["tool_name"] == "get_file_contents"
    )


@pytest.mark.asyncio
async def test_deduplicates_findings_and_blocks_suggestion_loop_from_slm() -> None:
    """Reject ```suggestion wrapper loops + deduplicate repeated Trivy rows."""
    repeated_loop = (
        "```suggestion\n"
        "- **AWS-0038**: Enable logging (modules/eks/main.tf, line 30)\n"
        "- **AWS-0038**: Enable logging (modules/eks/main.tf, line 30)\n"
        "- **AWS-0038**: Enable logging (modules/eks/main.tf, line 30)\n"
        "```"
    )
    llm = FakeLLMClient(
        [
            AIMessage(content="No issues found."),  # 0-tool -> static + trivy + tree
            AIMessage(content="No issues found."),  # after tree -> read main.tf
            AIMessage(content=repeated_loop),       # ugly suggestion loop -> replaced with grounded table
            AIMessage(content="Set `enabled_cluster_log_types = [\"api\", \"audit\"]` in `modules/eks/main.tf`."),
        ]
    )
    dup_trivy = (
        '{"counts": {"severity": {"MEDIUM": 3}}, "findings": ['
        '{"severity": "MEDIUM", "rule_id": "AWS-0038", "target": "modules/eks/main.tf", "start_line": 30, "title": "Enable logging"},'
        '{"severity": "MEDIUM", "rule_id": "AWS-0038", "target": "modules/eks/main.tf", "start_line": 30, "title": "Enable logging"},'
        '{"severity": "MEDIUM", "rule_id": "AWS-0038", "target": "modules/eks/main.tf", "start_line": 30, "title": "Enable logging"}'
        "]}"
    )
    mcp = FakeMCPClient(
        outputs={
            "run_static_analysis": '{"complexity": {"files_analyzed": 5, "total_nloc": 200}, "semgrep": {"findings": []}}',
            "run_trivy_scan": dup_trivy,
            "get_repository_tree": '{"tree": [{"path": "main.tf", "type": "blob"}]}',
            "get_file_contents": 'module "eks" {}',
        }
    )

    agent = CodeAnalystAgent(llm_client=llm, mcp_client=mcp, max_tool_calls=12)
    result = await agent.build_subgraph().ainvoke(
        {
            "messages": [HumanMessage(content="analyse https://github.com/org/infra")],
            "target_agent": None,
            "selected_agent": "code_analyst",
            "routing_reason": "Code analysis",
            "tool_call_count": 0,
            "final_response": None,
            "auth_required": False,
            "metadata": {},
        }
    )

    assert "```suggestion" not in result["final_response"]
    assert result["final_response"].count("| `AWS-0038` |") == 1
    assert "enabled_cluster_log_types" in result["final_response"]


@pytest.mark.asyncio
async def test_recovers_from_leaked_inline_tool_json_and_extracts_function_key() -> None:
    """Recover when SLM emits unparsed inline tool JSON (`{\"function\": ...}`) or tool_call block."""
    from app.infrastructure.llm_client import OpenAICompatibleLLMClient

    tools = [
        {"type": "function", "function": {"name": "get_repository_tree", "parameters": {}}},
    ]
    raw_json = (
        '```json\n{"function": "get_repository_tree", '
        '"arguments": {"owner": "zerotrust-mlops", "repo": "mlops_infrastructure"}}\n```'
    )
    recovered = OpenAICompatibleLLMClient._extract_inline_tool_calls(raw_json, tools)
    assert len(recovered) == 1
    assert recovered[0]["name"] == "get_repository_tree"
    assert recovered[0]["args"]["repo"] == "mlops_infrastructure"

    llm = FakeLLMClient(
        [
            AIMessage(content=raw_json),  # leaked inline JSON -> evidence guard recovers with real tools
            AIMessage(content="No issues found."),
            AIMessage(content="No issues found."),
            AIMessage(content="Configure private VPC endpoints in `modules/vpc/main.tf`."),
        ]
    )
    mcp = FakeMCPClient(
        outputs={
            "run_static_analysis": '{"complexity": {"files_analyzed": 4, "total_nloc": 120}, "semgrep": {"findings": []}}',
            "run_trivy_scan": '{"counts": {"severity": {"HIGH": 1}}, "findings": [{"severity": "HIGH", "rule_id": "AWS-0164", "target": "modules/vpc/main.tf", "start_line": 34, "title": "Subnet public IP"}]}',
            "get_repository_tree": '{"tree": [{"path": "modules/vpc/main.tf", "type": "blob"}]}',
            "get_file_contents": 'resource "aws_subnet" "this" {}',
        }
    )

    agent = CodeAnalystAgent(llm_client=llm, mcp_client=mcp, max_tool_calls=12)
    result = await agent.build_subgraph().ainvoke(
        {
            "messages": [HumanMessage(content="https://github.com/zerotrust-mlops/mlops_infrastructure\nanalyse this repo")],
            "target_agent": None,
            "selected_agent": "code_analyst",
            "routing_reason": "Code analysis",
            "tool_call_count": 0,
            "final_response": None,
            "auth_required": False,
            "metadata": {},
        }
    )

    assert '"function": "get_repository_tree"' not in result["final_response"]
    assert "| `AWS-0164` |" in result["final_response"]


@pytest.mark.asyncio
async def test_test_debug_agent_grounds_failing_test_output_and_reads_java_files() -> None:
    """Parse run_repository_tests failures, fetch CalculatorTest/Calculator Java files, and synthesize root cause."""
    from app.agents.test_debugger.agent import TestDebuggerAgent

    llm = FakeLLMClient(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "run_repository_tests",
                        "args": {"repo_url": "https://github.com/org/Calculator-Software"},
                    }
                ],
            ),
            AIMessage(content="No issues found."),  # triggers tree recovery
            AIMessage(content="No issues found."),  # triggers Java source/test file reads
            AIMessage(content="No issues found."),  # triggers grounded test debug resynth
            AIMessage(
                content=(
                    "`Calculator.divide(double, double)` returns `Double.POSITIVE_INFINITY` instead of "
                    "throwing `IllegalArgumentException` when `b == 0`."
                )
            ),
        ]
    )
    failing_mvn = (
        '{"repo_url": "https://github.com/org/Calculator-Software", "status": "failed", '
        '"detected_stack": "java", "command": "mvn -B jacoco:prepare-agent test jacoco:report", '
        '"exit_code": 1, "output": "[ERROR] Tests run: 6, Failures: 1, Errors: 0\\n'
        '[ERROR] CalculatorTest.testDivideByZero:40 Expected java.lang.IllegalArgumentException to be thrown\\n'
        '[ERROR] Please refer to /tmp/sandbox_repo_123/repo/target/surefire-reports\\n'
        '[ERROR] -> [Help 1]"}'
    )
    mcp = FakeMCPClient(
        outputs={
            "run_repository_tests": failing_mvn,
            "get_repository_tree": (
                '{"tree": ['
                '{"path": "src/main/java/com/calculator/Calculator.java", "type": "blob"}, '
                '{"path": "src/test/java/com/calculator/CalculatorTest.java", "type": "blob"}, '
                '{"path": "pom.xml", "type": "blob"}]}'
            ),
            "get_file_contents": "public double divide(double a, double b) { return a / b; }",
        }
    )

    agent = TestDebuggerAgent(llm_client=llm, mcp_client=mcp, max_tool_calls=14)
    result = await agent.build_subgraph().ainvoke(
        {
            "messages": [
                HumanMessage(
                    content="https://github.com/org/Calculator-Software , when i run test they dont pass"
                )
            ],
            "target_agent": None,
            "selected_agent": "test_debug_agent",
            "routing_reason": "Debug failing tests",
            "tool_call_count": 0,
            "final_response": None,
            "auth_required": False,
            "metadata": {},
        }
    )

    final_text = result["final_response"]
    assert "Test Execution Results" in final_text
    assert "CalculatorTest.testDivideByZero:40" in final_text
    assert "Please refer to" not in final_text
    assert "[Help 1]" not in final_text
    assert "CalculatorTest.java" in final_text
    assert "IllegalArgumentException" in final_text
    assert "Root Cause & Proposed Fix" in final_text


@pytest.mark.asyncio
async def test_documentation_agent_opens_pr_when_requested_with_oauth() -> None:
    """Draft README.md from markdown fence and open GitHub branch + commit + PR deterministically."""
    from types import SimpleNamespace

    from app.agents.documentation.agent import DocumentationAgent

    class _FakeTokenStore:
        def __init__(self, token: str | None) -> None:
            self._token = token

        async def get_token(self, user_id: str) -> SimpleNamespace | None:
            return SimpleNamespace(access_token=self._token) if self._token else None

    llm = FakeLLMClient(
        [
            AIMessage(content="No issues found."),  # triggers get_repository_tree
            AIMessage(content="No issues found."),  # triggers get_file_contents (README/py)
            AIMessage(
                content=(
                    "```markdown\n"
                    "# Deep Learning Atelier 3\n\n"
                    "Practical neural network lab.\n"
                    "```"
                )
            ),
        ]
    )
    mcp = FakeMCPClient(
        outputs={
            "get_repository_tree": '{"tree": [{"path": "Atelier3.ipynb", "type": "blob"}]}',
            "get_file_contents": '{"cells": [{"source": ["# Atelier 3"]}]}',
            "create_branch": '{"ref": "refs/heads/docs/update-readme"}',
            "create_or_update_file": '{"commit": {"html_url": "https://github.com/u/repo/commit/abc"}}',
            "create_pull_request": '{"html_url": "https://github.com/u/repo/pull/7"}',
        }
    )

    agent = DocumentationAgent(
        llm_client=llm,
        mcp_client=mcp,
        token_store=_FakeTokenStore("gho_valid_test_token"),
        max_tool_calls=12,
    )
    result = await agent.build_subgraph().ainvoke(
        {
            "messages": [
                HumanMessage(
                    content="write documentation and open a PR on github https://github.com/u/repo"
                )
            ],
            "target_agent": None,
            "selected_agent": "documentation_agent",
            "routing_reason": "Docs + PR",
            "tool_call_count": 0,
            "final_response": None,
            "auth_required": False,
            "metadata": {"user_id": "u-1"},
        }
    )

    tool_names = [c["tool_name"] for c in mcp.calls]
    assert "get_file_contents" in tool_names
    assert "create_branch" in tool_names
    assert "create_or_update_file" in tool_names
    assert "create_pull_request" in tool_names
    assert "https://github.com/u/repo/pull/7" in result["final_response"]


@pytest.mark.asyncio
async def test_documentation_agent_recovers_if_slm_calls_create_pull_request_prematurely() -> None:
    """If SLM calls create_pull_request first (failing with AUTH_REQUIRED), still prompt Connect GitHub cleanly."""
    from app.agents.documentation.agent import DocumentationAgent

    llm = FakeLLMClient(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_premature_pr",
                        "name": "create_pull_request",
                        "args": {"owner": "u", "repo": "repo", "title": "docs", "head": "x", "base": "main"},
                    }
                ],
            ),
            AIMessage(content="No issues found."),  # tree
            AIMessage(content="No issues found."),  # file reads
            AIMessage(content="```markdown\n# Repo\nReal docs content here for testing.\n```"),
        ]
    )
    mcp = FakeMCPClient(
        outputs={
            "get_repository_tree": '{"tree": [{"path": "app.py", "type": "blob"}]}',
            "get_file_contents": "print('hello')",
        }
    )

    agent = DocumentationAgent(llm_client=llm, mcp_client=mcp, max_tool_calls=12)
    result = await agent.build_subgraph().ainvoke(
        {
            "messages": [
                HumanMessage(
                    content="write documentation and open a PR on github https://github.com/u/repo"
                )
            ],
            "target_agent": None,
            "selected_agent": "documentation_agent",
            "routing_reason": "Docs + PR",
            "tool_call_count": 0,
            "final_response": None,
            "auth_required": False,
            "metadata": {},
        }
    )

    assert result["auth_required"] is True
    assert "Connect GitHub" in result["final_response"]


@pytest.mark.asyncio
async def test_devops_agent_parses_findings_key_and_blocks_no_issues_detected() -> None:
    """Parse hadolint/actionlint/semgrep_iac `findings` lists and block 'No issues detected.'."""
    from app.agents.devops.agent import DevOpsAgent

    llm = FakeLLMClient(
        [
            AIMessage(content="No issues detected."),  # 0-tool -> validate_devops_configs + tree
            AIMessage(content="No issues detected."),  # tree -> read Dockerfile/workflow
            AIMessage(content="No issues detected."),  # triggers resynth with real findings
            AIMessage(content="Pin `apk add` versions in `backend/Dockerfile.api` and SHA-pin GitHub Actions."),
        ]
    )
    devops_out = (
        '{"repo_url": "https://github.com/u/devops", "status": "failed", '
        '"hadolint": {"findings": [{"file": "backend/Dockerfile.api", "line": 22, "code": "DL3018", "level": "warning", "message": "Pin versions in apk add"}]}, '
        '"actionlint": {"findings": [{"file": ".github/workflows/ci-cd.yml", "line": 57, "level": "warning", "message": "SC2086: Double quote"}]}, '
        '"semgrep_iac": {"findings": [{"rule_id": "github-actions-mutable-action-tag", "severity": "WARNING", "file": ".github/workflows/ci-cd.yml", "line": 18, "message": "Pin action to commit SHA"}]}}'
    )
    mcp = FakeMCPClient(
        outputs={
            "validate_devops_configs": devops_out,
            "get_repository_tree": '{"tree": [{"path": "backend/Dockerfile.api", "type": "blob"}, {"path": ".github/workflows/ci-cd.yml", "type": "blob"}]}',
            "get_file_contents": "FROM node:20-alpine\nRUN apk add --no-cache curl",
        }
    )

    agent = DevOpsAgent(llm_client=llm, mcp_client=mcp, max_tool_calls=12)
    result = await agent.build_subgraph().ainvoke(
        {
            "messages": [HumanMessage(content="Audit Docker and CI in https://github.com/u/devops")],
            "target_agent": None,
            "selected_agent": "devops_agent",
            "routing_reason": "DevOps audit",
            "tool_call_count": 0,
            "final_response": None,
            "auth_required": False,
            "metadata": {},
        }
    )

    final_text = result["final_response"]
    assert "No issues detected" not in final_text
    assert "| `DL3018` |" in final_text
    assert "| `github-actions-mutable-action-tag` |" in final_text
    assert "backend/Dockerfile.api" in final_text


@pytest.mark.asyncio
async def test_mcp_client_compacts_large_validate_devops_configs_payload() -> None:
    """Ensure large Hadolint/Actionlint/Semgrep IaC outputs stay valid JSON under 8KB prompt guard cap."""
    import json
    from unittest.mock import AsyncMock

    from app.config import Settings
    from app.infrastructure.mcp_client import HTTPMCPClient

    client = HTTPMCPClient(Settings(llm_base_url="http://localhost:8080/v1"))
    huge_items = [
        {
            "file": f".github/workflows/ci-{i}.yml",
            "line": i,
            "rule_id": f"rule-{i}",
            "severity": "WARNING",
            "message": "X" * 500,
        }
        for i in range(40)
    ]
    client.execute_sandbox_json = AsyncMock(  # type: ignore[method-assign]
        return_value={
            "repo_url": "https://github.com/u/devops",
            "status": "failed",
            "valid": False,
            "errors_count": 1,
            "warnings_count": 40,
            "semgrep_iac": {"status": "completed", "findings": huge_items},
        }
    )
    out = await client._execute_sandbox_tool("validate_devops_configs", {"repo_url": "https://github.com/u/devops"})
    parsed = json.loads(out)
    assert len(out) < 4000
    assert len(parsed["semgrep_iac"]["findings"]) == 6


def test_router_keeps_followup_pr_requests_on_write_capable_agent() -> None:
    """Follow-up 'open a pull request' must not misroute from documentation_agent to read-only code_analyst."""
    from app.agents.documentation.agent import DocumentationAgent
    from app.agents.registry import AgentRegistry
    from app.graph.router_node import _normalize_plan_for_pr_followup

    reg = AgentRegistry()
    reg.register(CodeAnalystAgent(llm_client=FakeLLMClient([]), mcp_client=FakeMCPClient()))
    reg.register(DocumentationAgent(llm_client=FakeLLMClient([]), mcp_client=FakeMCPClient()))

    state = {
        "messages": [
            HumanMessage(content="write README for https://github.com/u/repo"),
            AIMessage(content="<document_artifact filename=\"README.md\"># Repo</document_artifact>"),
            HumanMessage(content="can you open the pull request in github!?"),
        ]
    }
    plan, _ = _normalize_plan_for_pr_followup(
        ["code_analyst"],
        "Open a PR",
        state,
        "can you open the pull request in github!?",
        reg,
    )
    assert plan == ["documentation_agent"]

