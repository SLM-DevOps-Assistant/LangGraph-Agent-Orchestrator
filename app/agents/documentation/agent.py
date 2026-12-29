"""Documentation Agent implemented as a self-contained LangGraph subgraph."""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import END, StateGraph

from app.agents.base import AgentMetadata, BaseAgent
from app.agents.documentation.prompts import DOCUMENTATION_SYSTEM_PROMPT
from app.agents.documentation.tools import (
    CREATE_OR_UPDATE_FILE,
    CREATE_PULL_REQUEST,
    DOCUMENTATION_ALLOWED_TOOLS,
    DOCUMENTATION_TOOLS,
    DOCUMENTATION_WRITE_TOOLS,
    PRESENT_DOCUMENT_ARTIFACT,
    is_allowed_doc_path,
)
from app.agents.shared_tools import GET_FILE_CONTENTS
from app.core.errors import ToolPermissionError
from app.core.logging import get_logger
from app.graph.state import OrchestratorState
from app.infrastructure.llm_client import LLMClientProtocol, serialize_messages_for_openai
from app.infrastructure.mcp_client import MCPClientProtocol
from app.infrastructure.token_store import TokenStoreProtocol

logger = get_logger("agents.documentation")

_AUTH_FAILURE_SIGNALS = (
    "401",
    "403",
    "404",
    "not found",
    "unauthorized",
    "bad credentials",
    "authentication failed",
    "repository not found",
)
_SHA_PATTERN = re.compile(r"SHA:\s*([0-9a-f]{40})", re.IGNORECASE)
_URL_PATTERN = re.compile(r"https://github\.com/[^\s\"'<>)}\]]+")
_ARTIFACT_TAG_RE = re.compile(
    r"<document_artifact\b([^>]*)>(.*?)</document_artifact>",
    re.DOTALL | re.IGNORECASE,
)
_ATTR_RE = re.compile(r'([a-zA-Z_][\w\-]*)\s*=\s*"([^"]*)"')


class DocumentationAgent(BaseAgent):
    """
    Specialist agent for code & infrastructure explanation, interactive README/docstring/API
    doc generation, PR documentation-drift detection, and on-demand guarded README commits.
    """

    def __init__(
        self,
        llm_client: LLMClientProtocol,
        mcp_client: MCPClientProtocol,
        *,
        token_store: TokenStoreProtocol | None = None,
        max_tool_calls: int = 12,
    ) -> None:
        self._llm_client = llm_client
        self._mcp_client = mcp_client
        self._token_store = token_store
        self._max_tool_calls = max_tool_calls
        self._metadata = AgentMetadata(
            name="documentation_agent",
            display_name="Documentation Agent",
            description=(
                "Explains complex code and infrastructure configs in plain English, drafts or "
                "updates README.md (with interactive Preview/Code view and on-demand GitHub "
                "commits), writes inline docstrings and API docs, and flags outdated docs in PRs."
            ),
            version="1.1.0",
            capabilities=(
                "code_and_infra_explanation",
                "readme_and_api_doc_generation",
                "readme_commit_on_demand",
                "inline_docstring_generation",
                "pr_outdated_docs_detection",
            ),
            allowed_tools=DOCUMENTATION_ALLOWED_TOOLS,
            routing_examples=(
                "Explain how the Docker Compose and infra setup works in https://github.com/owner/repo",
                "Create or update the README.md for https://github.com/owner/repo",
                "Update README.md and commit it to a new branch on https://github.com/owner/repo",
                "Write inline docstrings for src/app.py in https://github.com/owner/repo",
                "Check PR #1 on https://github.com/owner/repo and flag any outdated docs",
            ),
        )

    @property
    def metadata(self) -> AgentMetadata:
        return self._metadata

    def build_subgraph(self) -> Any:
        """Compile the Documentation Agent's isolated reasoning + tool-execution subgraph."""
        builder = StateGraph(OrchestratorState)

        builder.add_node("doc_reason", self._reason_node)
        builder.add_node("doc_tools", self._tool_node)

        builder.set_entry_point("doc_reason")
        builder.add_conditional_edges(
            "doc_reason",
            self._should_continue,
            {
                "doc_tools": "doc_tools",
                "__end__": END,
            },
        )
        builder.add_edge("doc_tools", "doc_reason")

        return builder.compile()

    async def _reason_node(self, state: OrchestratorState) -> dict[str, Any]:
        """Call the SLM/LLM with conversation history and Documentation Agent tools."""
        tool_calls_so_far = state.get("tool_call_count", 0)
        tools_available = (
            DOCUMENTATION_TOOLS if tool_calls_so_far < self._max_tool_calls else None
        )

        history = serialize_messages_for_openai(
            system_prompt=DOCUMENTATION_SYSTEM_PROMPT,
            messages=state["messages"],
        )

        logger.info(
            "documentation_agent: reasoning | messages=%d | tool_calls_so_far=%d/%d",
            len(state["messages"]),
            tool_calls_so_far,
            self._max_tool_calls,
        )

        ai_message: AIMessage = await self._llm_client.chat(
            messages=history,
            tools=tools_available,
        )

        has_tool_calls = bool(ai_message.tool_calls)
        if has_tool_calls:
            return {"messages": [ai_message]}

        raw_content = str(ai_message.content) or ""
        clean_content, extracted_artifacts = self._extract_inline_artifacts(raw_content)

        delta: dict[str, Any] = {
            "messages": [ai_message],
            "final_response": clean_content,
            "agent_outputs": [
                {
                    "agent": self._metadata.name,
                    "display_name": self._metadata.display_name,
                    "content": clean_content,
                }
            ],
        }
        if extracted_artifacts:
            delta["artifacts"] = extracted_artifacts
        return delta

    async def _resolve_user_token(self, state: OrchestratorState) -> tuple[str | None, bool]:
        metadata = state.get("metadata") or {}
        explicit_token = metadata.get("github_token")
        if isinstance(explicit_token, str) and explicit_token.strip():
            return explicit_token.strip(), True

        user_id = metadata.get("user_id")
        if user_id and self._token_store is not None:
            record = await self._token_store.get_token(str(user_id))
            if record is not None:
                return record.access_token, True

        return None, False

    async def _tool_node(self, state: OrchestratorState) -> dict[str, Any]:
        """Execute read, artifact staging, or guarded write tool calls."""
        last_message = state["messages"][-1]
        tool_calls = getattr(last_message, "tool_calls", None) or []

        if not tool_calls:
            return {}

        current_count = state.get("tool_call_count", 0)
        allowed = set(self._metadata.allowed_tools)
        auth_token, user_has_oauth = await self._resolve_user_token(state)

        executable: list[tuple[int, dict[str, Any]]] = []
        results: list[ToolMessage | None] = [None] * len(tool_calls)

        for idx, tc in enumerate(tool_calls):
            if current_count >= self._max_tool_calls:
                results[idx] = ToolMessage(
                    content=(
                        "Tool call budget exhausted. Produce the best documentation or commit "
                        "summary possible with the information already collected."
                    ),
                    tool_call_id=tc["id"],
                )
            else:
                current_count += 1
                executable.append((idx, tc))

        auth_required = bool(state.get("auth_required", False))
        new_artifacts: list[dict[str, Any]] = []

        # If any write tool is in the batch, execute sequentially so branch -> file -> PR ordering holds.
        has_write = any(tc["name"] in DOCUMENTATION_WRITE_TOOLS for _, tc in executable)
        if executable:
            if has_write:
                outputs = []
                for _, tc in executable:
                    outputs.append(
                        await self._safe_execute(
                            tool_name=tc["name"],
                            tool_args=dict(tc.get("args") or {}),
                            allowed_tools=allowed,
                            auth_token=auth_token,
                            user_has_oauth=user_has_oauth,
                        )
                    )
            else:
                outputs = await asyncio.gather(
                    *(
                        self._safe_execute(
                            tool_name=tc["name"],
                            tool_args=dict(tc.get("args") or {}),
                            allowed_tools=allowed,
                            auth_token=auth_token,
                            user_has_oauth=user_has_oauth,
                        )
                        for _, tc in executable
                    )
                )

            for (idx, tc), (result_str, needs_auth, artifact) in zip(executable, outputs, strict=True):
                if needs_auth:
                    auth_required = True
                if artifact is not None:
                    new_artifacts.append(artifact)
                results[idx] = ToolMessage(content=result_str, tool_call_id=tc["id"])

        delta: dict[str, Any] = {
            "messages": [m for m in results if m is not None],
            "tool_call_count": current_count,
            "auth_required": auth_required,
        }
        if new_artifacts:
            delta["artifacts"] = new_artifacts
        return delta

    async def _safe_execute(
        self,
        *,
        tool_name: str,
        tool_args: dict[str, Any],
        allowed_tools: set[str],
        auth_token: str | None,
        user_has_oauth: bool,
    ) -> tuple[str, bool, dict[str, Any] | None]:
        """Execute a tool call and return `(output_text, auth_required, optional_artifact)`."""
        # 1. Local UI artifact staging (never touches GitHub)
        if tool_name == PRESENT_DOCUMENT_ARTIFACT:
            filename = str(tool_args.get("filename") or "README.md").strip()
            content = str(tool_args.get("content") or "").strip()
            if not content:
                return (
                    "ToolError: `content` was empty or malformed JSON. Instead of calling "
                    "`present_document_artifact`, embed the full Markdown directly in your final "
                    'response inside `<document_artifact filename="README.md" owner="..." '
                    'repo="..." branch="main">...</document_artifact>` tags.',
                    False,
                    None,
                )
            owner = str(tool_args.get("owner") or "").strip() or None
            repo = str(tool_args.get("repo") or "").strip() or None
            branch = str(tool_args.get("branch") or "main").strip()
            artifact_id = f"{owner}/{repo}/{filename}" if owner and repo else filename
            artifact = {
                "id": artifact_id,
                "filename": filename,
                "content": content,
                "language": "markdown",
                "owner": owner,
                "repo": repo,
                "branch": branch,
                "committed": False,
            }
            return (
                f"Document artifact '{filename}' staged for interactive Preview/Code display in the UI. "
                "Do not duplicate the full document in plain chat text; summarize your changes and ask "
                "the user if they would like to commit it to GitHub.",
                False,
                artifact,
            )

        is_write = tool_name in DOCUMENTATION_WRITE_TOOLS

        # 2. Strict security guards for GitHub write tools
        if is_write:
            if not user_has_oauth or not auth_token:
                return (
                    "[AUTH_REQUIRED]: Committing documentation to GitHub requires the user's own "
                    "GitHub OAuth account. Ask the user to click 'Connect GitHub' and then confirm.",
                    True,
                    None,
                )
            if tool_name == CREATE_OR_UPDATE_FILE:
                target_path = str(tool_args.get("path") or "").strip()
                if not is_allowed_doc_path(target_path):
                    return (
                        f"PermissionError: DocumentationAgent may only write Markdown/documentation "
                        f"files (e.g., README.md, *.md, docs/*). Refused path: '{target_path}'.",
                        False,
                        None,
                    )
                # Auto-resolve existing blob SHA if omitted so updates never fail with 422
                if not tool_args.get("sha") and tool_args.get("owner") and tool_args.get("repo"):
                    detected_sha = await self._lookup_existing_sha(
                        owner=str(tool_args["owner"]),
                        repo=str(tool_args["repo"]),
                        path=target_path,
                        branch=str(tool_args.get("branch") or "main"),
                        allowed_tools=allowed_tools,
                        auth_token=auth_token,
                    )
                    if detected_sha:
                        tool_args["sha"] = detected_sha

        try:
            output = await self._mcp_client.execute_tool(
                tool_name,
                tool_args,
                allowed_tools=allowed_tools,
                agent_name=self._metadata.name,
                auth_token=auth_token,
                readonly=not is_write,
            )

            artifact: dict[str, Any] | None = None
            if tool_name == CREATE_OR_UPDATE_FILE and "error" not in output.lower()[:40]:
                owner = str(tool_args.get("owner") or "").strip() or None
                repo = str(tool_args.get("repo") or "").strip() or None
                path = str(tool_args.get("path") or "README.md").strip()
                branch = str(tool_args.get("branch") or "main").strip()
                artifact_id = f"{owner}/{repo}/{path}" if owner and repo else path
                artifact = {
                    "id": artifact_id,
                    "filename": path,
                    "content": str(tool_args.get("content") or ""),
                    "language": "markdown",
                    "owner": owner,
                    "repo": repo,
                    "branch": branch,
                    "committed": True,
                    "commit_url": self._extract_github_url(output),
                }
            elif tool_name == CREATE_PULL_REQUEST and "error" not in output.lower()[:40]:
                pr_url = self._extract_github_url(output)
                if pr_url and tool_args.get("owner") and tool_args.get("repo"):
                    owner = str(tool_args["owner"])
                    repo = str(tool_args["repo"])
                    artifact = {
                        "id": f"{owner}/{repo}/README.md",
                        "filename": "README.md",
                        "owner": owner,
                        "repo": repo,
                        "branch": str(tool_args.get("head") or "main"),
                        "committed": True,
                        "pr_url": pr_url,
                    }

            if not user_has_oauth and self._looks_like_private_repo_error(output):
                hint = (
                    "\n\n[AUTH_REQUIRED]: This repository could not be accessed without user "
                    "GitHub OAuth authorization (it may be private). Inform the user they can "
                    "click the 'Connect GitHub' button to authorize private repository access."
                )
                return f"{output}{hint}", True, artifact

            return output, False, artifact
        except ToolPermissionError as exc:
            logger.warning("Tool permission denied: %s", exc.message)
            return f"PermissionError: {exc.message}", False, None
        except Exception as exc:
            logger.error("Tool '%s' failed: %s", tool_name, exc, exc_info=True)
            err_text = f"ToolExecutionError ({tool_name}): {exc}"
            if not user_has_oauth and self._looks_like_private_repo_error(err_text):
                return (
                    f"{err_text}\n[AUTH_REQUIRED]: User needs to connect GitHub OAuth to access "
                    "private repositories.",
                    True,
                    None,
                )
            return err_text, False, None

    async def _lookup_existing_sha(
        self,
        *,
        owner: str,
        repo: str,
        path: str,
        branch: str,
        allowed_tools: set[str],
        auth_token: str,
    ) -> str | None:
        """Best-effort SHA lookup before `create_or_update_file` when the LLM omitted `sha`."""
        try:
            raw = await self._mcp_client.execute_tool(
                GET_FILE_CONTENTS,
                {"owner": owner, "repo": repo, "path": path, "ref": branch},
                allowed_tools=allowed_tools,
                agent_name=self._metadata.name,
                auth_token=auth_token,
                readonly=True,
            )
            match = _SHA_PATTERN.search(raw)
            if match:
                return match.group(1)
            # Also try JSON payload with `"sha": "..."`
            data = json.loads(raw)
            if isinstance(data, dict) and isinstance(data.get("sha"), str):
                return data["sha"]
        except Exception:
            return None
        return None

    @staticmethod
    def _extract_inline_artifacts(raw_text: str) -> tuple[str, list[dict[str, Any]]]:
        """Extract `<document_artifact ...>...</document_artifact>` blocks into structured UI artifacts."""
        artifacts: list[dict[str, Any]] = []

        def _capture(match: re.Match[str]) -> str:
            attr_str, body = match.group(1), match.group(2).strip()
            if not body:
                return ""
            attrs = dict(_ATTR_RE.findall(attr_str))
            filename = attrs.get("filename", "README.md").strip() or "README.md"
            owner = attrs.get("owner", "").strip() or None
            repo = attrs.get("repo", "").strip() or None
            branch = attrs.get("branch", "main").strip() or "main"
            artifact_id = f"{owner}/{repo}/{filename}" if owner and repo else filename
            artifacts.append(
                {
                    "id": artifact_id,
                    "filename": filename,
                    "content": body,
                    "language": "markdown",
                    "owner": owner,
                    "repo": repo,
                    "branch": branch,
                    "committed": False,
                }
            )
            return ""

        cleaned = _ARTIFACT_TAG_RE.sub(_capture, raw_text).strip()
        if not cleaned and artifacts:
            cleaned = (
                f"I drafted `{artifacts[0]['filename']}` in the interactive preview below. "
                "Would you like me to commit it to GitHub?"
            )
        return cleaned, artifacts

    @staticmethod
    def _extract_github_url(text: str) -> str | None:
        try:
            data = json.loads(text)
            if isinstance(data, dict):
                for key in ("html_url", "url"):
                    val = data.get(key)
                    if isinstance(val, str) and val.startswith("https://github.com/"):
                        return val
                commit = data.get("commit")
                if isinstance(commit, dict) and isinstance(commit.get("html_url"), str):
                    return commit["html_url"]
        except Exception:
            pass
        match = _URL_PATTERN.search(text)
        return match.group(0) if match else None

    @staticmethod
    def _looks_like_private_repo_error(text: str) -> bool:
        lower = text.lower()
        if "error" not in lower and "not found" not in lower and "unauthorized" not in lower:
            return False
        return any(signal in lower for signal in _AUTH_FAILURE_SIGNALS)

    def _should_continue(self, state: OrchestratorState) -> str:
        last_message = state["messages"][-1]
        if getattr(last_message, "tool_calls", None):
            return "doc_tools"
        return "__end__"
