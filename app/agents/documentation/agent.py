"""Documentation Agent implemented as a self-contained LangGraph subgraph."""

from __future__ import annotations

import asyncio
import json
import re
import time
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import END, StateGraph

from app.agents.artifacts import extract_github_url, extract_inline_artifacts
from app.agents.base import AgentMetadata, BaseAgent
from app.agents.documentation.prompts import DOCUMENTATION_SYSTEM_PROMPT
from app.agents.documentation.tools import (
    CREATE_BRANCH,
    CREATE_OR_UPDATE_FILE,
    CREATE_PULL_REQUEST,
    DOCUMENTATION_ALLOWED_TOOLS,
    DOCUMENTATION_WRITE_TOOLS,
    PRESENT_DOCUMENT_ARTIFACT,
    get_documentation_tools,
    is_allowed_doc_path,
)
from app.agents.evidence_guard import extract_repo_target, finalize_reason_turn
from app.agents.project_context import append_project_context, inject_project_hint_into_messages
from app.agents.shared_tools import (
    GET_FILE_CONTENTS,
    GITLAB_CREATE_BRANCH,
    GITLAB_CREATE_MERGE_REQUEST,
    GITLAB_CREATE_OR_UPDATE_FILE,
    detect_vcs_provider,
    looks_like_private_repo_error,
    resolve_provider_token,
)
from app.core.errors import ToolPermissionError
from app.core.logging import get_logger
from app.graph.state import OrchestratorState
from app.infrastructure.llm_client import (
    FINAL_SYNTHESIS_DIRECTIVE,
    LLMClientProtocol,
    serialize_messages_for_openai,
)
from app.infrastructure.mcp_client import MCPClientProtocol
from app.infrastructure.streaming import get_stream_emitter, suppress_token_stream
from app.infrastructure.token_store import TokenStoreProtocol

logger = get_logger("agents.documentation")

_SHA_PATTERN = re.compile(r"SHA:\s*([0-9a-f]{40})", re.IGNORECASE)
_EXPLICIT_PR_REQUEST_RE = re.compile(
    r"\b(?:open|create|make|submit|raise)\s+(?:a\s+|the\s+|an\s+)?(?:pr|pull\s+request|mr|merge\s+request)\b"
    r"|\b(?:commit|push)\b.*\b(?:github|gitlab|branch|pr|pull\s+request|readme)\b",
    re.IGNORECASE,
)
_NEGATED_PR_RE = re.compile(
    r"\b(?:do\s+not|don't|dont|without|no)\s+(?:commit|push|open\s+(?:a\s+)?(?:pr|pull\s+request))\b",
    re.IGNORECASE,
)
_MARKDOWN_FENCE_RE = re.compile(r"```(?:markdown|md)\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)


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
        """Call the SLM/LLM with conversation history and provider-scoped Documentation tools."""
        tool_calls_so_far = state.get("tool_call_count", 0)
        provider = detect_vcs_provider(state["messages"], metadata=state.get("metadata"))
        tools_available = (
            get_documentation_tools(provider) if tool_calls_so_far < self._max_tool_calls else None
        )

        history = inject_project_hint_into_messages(
            serialize_messages_for_openai(
                system_prompt=append_project_context(
                    DOCUMENTATION_SYSTEM_PROMPT, state.get("metadata")
                ),
                messages=state["messages"],
            ),
            state.get("metadata"),
        )
        if tools_available is None:
            history.append({"role": "user", "content": FINAL_SYNTHESIS_DIRECTIVE})

        logger.info(
            "documentation_agent: reasoning | messages=%d | tool_calls_so_far=%d/%d",
            len(state["messages"]),
            tool_calls_so_far,
            self._max_tool_calls,
        )

        with suppress_token_stream():
            ai_message: AIMessage = await self._llm_client.chat(
                messages=history,
                tools=tools_available,
            )
            ai_message = await finalize_reason_turn(
                agent_name=self._metadata.name,
                state=state,
                llm_client=self._llm_client,
                history=history,
                ai_message=ai_message,
                provider=provider,
                max_tool_calls=self._max_tool_calls,
                allowed_tools=self._metadata.allowed_tools,
            )

        has_tool_calls = bool(ai_message.tool_calls)
        if has_tool_calls:
            return {"messages": [ai_message]}

        raw_content = str(ai_message.content) or ""
        clean_content, extracted_artifacts = extract_inline_artifacts(raw_content)
        emitter = get_stream_emitter()

        pr_override = await self._maybe_execute_doc_pr_workflow(
            state=state,
            provider=provider,
            raw_content=raw_content,
            clean_content=clean_content,
            extracted_artifacts=extracted_artifacts,
        )
        if pr_override is not None:
            pr_content, pr_artifacts, pr_auth_required, pr_auth_provider, pr_calls = pr_override
            if emitter is not None and pr_content:
                emitter.emit_delta(pr_content)
            delta: dict[str, Any] = {
                "messages": [AIMessage(content=pr_content)],
                "final_response": pr_content,
                "agent_outputs": [
                    {
                        "agent": self._metadata.name,
                        "display_name": self._metadata.display_name,
                        "content": pr_content,
                    }
                ],
                "tool_call_count": state.get("tool_call_count", 0) + pr_calls,
                "auth_required": bool(state.get("auth_required", False)) or pr_auth_required,
                "auth_provider": pr_auth_provider or state.get("auth_provider"),
            }
            if pr_artifacts:
                delta["artifacts"] = pr_artifacts
            return delta

        if emitter is not None and clean_content:
            emitter.emit_delta(clean_content)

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
        provider = detect_vcs_provider(state["messages"], metadata=state.get("metadata"))
        return await resolve_provider_token(state, self._token_store, provider)

    async def _tool_node(self, state: OrchestratorState) -> dict[str, Any]:
        """Execute read, artifact staging, or guarded write tool calls."""
        last_message = state["messages"][-1]
        tool_calls = getattr(last_message, "tool_calls", None) or []

        if not tool_calls:
            return {}

        current_count = state.get("tool_call_count", 0)
        allowed = set(self._metadata.allowed_tools)
        provider = detect_vcs_provider(state["messages"], metadata=state.get("metadata"))
        auth_token, user_has_oauth = await resolve_provider_token(
            state, self._token_store, provider
        )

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
        auth_provider = state.get("auth_provider")
        new_artifacts: list[dict[str, Any]] = []

        # If any write tool is in the batch, execute sequentially so branch -> file -> PR ordering holds.
        has_write = any(tc["name"] in DOCUMENTATION_WRITE_TOOLS for _, tc in executable)
        if executable:
            if has_write:
                committed_file = any(
                    tc.get("name") in {CREATE_OR_UPDATE_FILE, GITLAB_CREATE_OR_UPDATE_FILE}
                    for msg in state["messages"]
                    for tc in (getattr(msg, "tool_calls", None) or ())
                )
                outputs = []
                for _, tc in executable:
                    if (
                        tc["name"] in {CREATE_PULL_REQUEST, GITLAB_CREATE_MERGE_REQUEST}
                        and not committed_file
                    ):
                        outputs.append(
                            (
                                "ToolError: Inspect the repository with `get_repository_tree` and "
                                "`get_file_contents`, draft the `README.md`, and let the workflow "
                                "commit it before calling `create_pull_request`.",
                                False,
                                None,
                            )
                        )
                        continue
                    res = await self._safe_execute(
                        tool_name=tc["name"],
                        tool_args=dict(tc.get("args") or {}),
                        allowed_tools=allowed,
                        auth_token=auth_token,
                        user_has_oauth=user_has_oauth,
                        provider=provider,
                    )
                    if tc["name"] in {CREATE_OR_UPDATE_FILE, GITLAB_CREATE_OR_UPDATE_FILE} and not res[1]:
                        committed_file = True
                    outputs.append(res)
            else:
                outputs = await asyncio.gather(
                    *(
                        self._safe_execute(
                            tool_name=tc["name"],
                            tool_args=dict(tc.get("args") or {}),
                            allowed_tools=allowed,
                            auth_token=auth_token,
                            user_has_oauth=user_has_oauth,
                            provider=provider,
                        )
                        for _, tc in executable
                    )
                )

            for (idx, tc), (result_str, needs_auth, artifact) in zip(executable, outputs, strict=True):
                if needs_auth:
                    auth_required = True
                    auth_provider = provider
                if artifact is not None:
                    new_artifacts.append(artifact)
                results[idx] = ToolMessage(content=result_str, tool_call_id=tc["id"])

        delta: dict[str, Any] = {
            "messages": [m for m in results if m is not None],
            "tool_call_count": current_count,
            "auth_required": auth_required,
            "auth_provider": auth_provider,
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
        provider: str = "github",
    ) -> tuple[str, bool, dict[str, Any] | None]:
        """Execute a tool call and return `(output_text, auth_required, optional_artifact)`."""
        provider_label = "GitLab" if provider == "gitlab" else "GitHub"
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
                    f"[AUTH_REQUIRED]: Committing documentation to {provider_label} requires the "
                    f"user's own {provider_label} OAuth account. Ask the user to click "
                    f"'Connect {provider_label}' and then confirm.",
                    True,
                    None,
                )
            if tool_name in {CREATE_OR_UPDATE_FILE, GITLAB_CREATE_OR_UPDATE_FILE}:
                target_path = str(tool_args.get("path") or tool_args.get("file_path") or "").strip()
                if not is_allowed_doc_path(target_path):
                    return (
                        f"PermissionError: DocumentationAgent may only write Markdown/documentation "
                        f"files (e.g., README.md, *.md, docs/*). Refused path: '{target_path}'.",
                        False,
                        None,
                    )
                # Auto-resolve existing GitHub blob SHA if omitted so updates never fail with 422
                if (
                    tool_name == CREATE_OR_UPDATE_FILE
                    and not tool_args.get("sha")
                    and tool_args.get("owner")
                    and tool_args.get("repo")
                ):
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
                    "commit_url": extract_github_url(output),
                }
            elif tool_name == CREATE_PULL_REQUEST and "error" not in output.lower()[:40]:
                pr_url = extract_github_url(output)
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

            if looks_like_private_repo_error(output, user_has_oauth=user_has_oauth):
                hint = (
                    f"\n\n[AUTH_REQUIRED]: This repository could not be accessed "
                    f"({'stored OAuth credentials were rejected (401)' if user_has_oauth else f'without user {provider_label} OAuth authorization (it may be private)'}). "
                    f"Click 'Connect {provider_label}' (or reconnect) to authorize {provider_label} access."
                )
                return f"{output}{hint}", True, artifact

            return output, False, artifact
        except ToolPermissionError as exc:
            logger.warning("Tool permission denied: %s", exc.message)
            return f"PermissionError: {exc.message}", False, None
        except Exception as exc:
            logger.error("Tool '%s' failed: %s", tool_name, exc, exc_info=True)
            err_text = f"ToolExecutionError ({tool_name}): {exc}"
            if looks_like_private_repo_error(err_text, user_has_oauth=user_has_oauth):
                return (
                    f"{err_text}\n[AUTH_REQUIRED]: User needs to connect {provider_label} OAuth "
                    f"to access private {provider_label} repositories.",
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

    async def _maybe_execute_doc_pr_workflow(
        self,
        *,
        state: OrchestratorState,
        provider: str,
        raw_content: str,
        clean_content: str,
        extracted_artifacts: list[dict[str, Any]],
    ) -> tuple[str, list[dict[str, Any]], bool, str | None, int] | None:
        """
        Deterministically commit drafted `README.md` and open a PR/MR when explicitly requested
        so compact 3B models never fail a 3-step branch -> file -> PR tool sequence.
        """
        messages = state.get("messages") or []
        latest_prompt = ""
        turn_start = 0
        for idx in range(len(messages) - 1, -1, -1):
            if getattr(messages[idx], "type", None) == "human":
                latest_prompt = str(getattr(messages[idx], "content", "") or "")
                turn_start = idx
                break
        if not _EXPLICIT_PR_REQUEST_RE.search(latest_prompt) or _NEGATED_PR_RE.search(latest_prompt):
            return None

        # Skip only if a PR/MR tool actually succeeded in the current user turn
        succeeded_pr_ids: set[str] = set()
        for msg in messages[turn_start:]:
            if getattr(msg, "type", None) == "tool":
                tid = str(getattr(msg, "tool_call_id", "") or "")
                txt = str(getattr(msg, "content", "") or "")
                if (
                    tid
                    and extract_github_url(txt)
                    and "[auth_required]" not in txt.lower()
                    and "error" not in txt.lower()[:60]
                ):
                    succeeded_pr_ids.add(tid)
        for msg in messages[turn_start:]:
            for tc in getattr(msg, "tool_calls", None) or ():
                if tc.get("name") in {CREATE_PULL_REQUEST, GITLAB_CREATE_MERGE_REQUEST}:
                    if str(tc.get("id") or "") in succeeded_pr_ids:
                        return None

        target = extract_repo_target(messages, state.get("metadata"), provider)
        if target is None:
            return None

        doc_content = self._resolve_drafted_markdown(
            raw_content=raw_content,
            clean_content=clean_content,
            extracted_artifacts=extracted_artifacts,
            messages=messages,
        )
        if not doc_content:
            return None

        auth_token, user_has_oauth = await self._resolve_user_token(state)
        provider_label = "GitLab" if provider == "gitlab" else "GitHub"
        if not user_has_oauth or not auth_token:
            msg = (
                f"To commit `README.md` and open a Pull Request on `{target.owner}/{target.repo}`, "
                f"connect your **{provider_label}** account first (click **Connect {provider_label}** "
                "in the sidebar) and re-send, or use **Commit to GitHub** on the preview card."
            )
            return msg, extracted_artifacts, True, provider, 0

        emitter = get_stream_emitter()
        if emitter is not None:
            emitter.emit_status(f"Opening Pull Request on {target.owner}/{target.repo}", stage="tool")

        allowed = set(self._metadata.allowed_tools)
        calls_made = 0
        base_branch = target.branch or "main"
        target_branch = f"docs/update-readme-{int(time.time()) % 10000}"

        if provider == "gitlab":
            project_path = f"{target.owner}/{target.repo}"
            br_out, br_auth, _ = await self._safe_execute(
                tool_name=GITLAB_CREATE_BRANCH,
                tool_args={"project_path": project_path, "branch": target_branch, "ref": base_branch},
                allowed_tools=allowed,
                auth_token=auth_token,
                user_has_oauth=user_has_oauth,
                provider=provider,
            )
            calls_made += 1
            if br_auth:
                return br_out, extracted_artifacts, True, provider, calls_made

            cm_out, cm_auth, _ = await self._safe_execute(
                tool_name=GITLAB_CREATE_OR_UPDATE_FILE,
                tool_args={
                    "project_path": project_path,
                    "file_path": "README.md",
                    "content": doc_content,
                    "commit_message": "docs: add README.md",
                    "branch": target_branch,
                },
                allowed_tools=allowed,
                auth_token=auth_token,
                user_has_oauth=user_has_oauth,
                provider=provider,
            )
            calls_made += 1
            if cm_auth or cm_out.startswith(("ToolExecutionError", "MCP Tool Error:", "PermissionError")):
                return cm_out, extracted_artifacts, cm_auth, provider if cm_auth else None, calls_made

            mr_out, mr_auth, mr_art = await self._safe_execute(
                tool_name=GITLAB_CREATE_MERGE_REQUEST,
                tool_args={
                    "project_path": project_path,
                    "source_branch": target_branch,
                    "target_branch": base_branch,
                    "title": "docs: add README.md",
                    "description": "Automated documentation update generated by Documentation Agent.",
                },
                allowed_tools=allowed,
                auth_token=auth_token,
                user_has_oauth=user_has_oauth,
                provider=provider,
            )
            calls_made += 1
            pr_url = extract_github_url(mr_out)
            commit_url = extract_github_url(cm_out)
            artifacts = [mr_art] if mr_art else extracted_artifacts
            summary = self._format_pr_summary(
                owner=target.owner,
                repo=target.repo,
                branch=target_branch,
                base_branch=base_branch,
                commit_url=commit_url,
                pr_url=pr_url,
                raw_pr_output=mr_out,
            )
            return summary, artifacts, mr_auth, provider if mr_auth else None, calls_made

        # GitHub flow: create branch (fallback to master if main absent), commit README.md, open PR
        br_out, br_auth, _ = await self._safe_execute(
            tool_name=CREATE_BRANCH,
            tool_args={
                "owner": target.owner,
                "repo": target.repo,
                "branch": target_branch,
                "from_branch": base_branch,
            },
            allowed_tools=allowed,
            auth_token=auth_token,
            user_has_oauth=user_has_oauth,
            provider=provider,
        )
        calls_made += 1
        if br_auth:
            return br_out, extracted_artifacts, True, provider, calls_made
        if base_branch == "main" and "not found" in br_out.lower():
            base_branch = "master"
            br_out, br_auth, _ = await self._safe_execute(
                tool_name=CREATE_BRANCH,
                tool_args={
                    "owner": target.owner,
                    "repo": target.repo,
                    "branch": target_branch,
                    "from_branch": base_branch,
                },
                allowed_tools=allowed,
                auth_token=auth_token,
                user_has_oauth=user_has_oauth,
                provider=provider,
            )
            calls_made += 1

        if br_out.startswith(("ToolExecutionError", "MCP Tool Error:")):
            return (
                f"Failed to create branch on `{target.owner}/{target.repo}`: `{br_out[:240]}`",
                extracted_artifacts,
                br_auth,
                provider if br_auth else None,
                calls_made,
            )

        cm_out, cm_auth, cm_art = await self._safe_execute(
            tool_name=CREATE_OR_UPDATE_FILE,
            tool_args={
                "owner": target.owner,
                "repo": target.repo,
                "path": "README.md",
                "content": doc_content,
                "message": "docs: add README.md",
                "branch": target_branch,
            },
            allowed_tools=allowed,
            auth_token=auth_token,
            user_has_oauth=user_has_oauth,
            provider=provider,
        )
        calls_made += 1
        if cm_auth or cm_out.startswith(("ToolExecutionError", "MCP Tool Error:", "PermissionError")):
            return (
                f"Failed to commit `README.md` to `{target.owner}/{target.repo}` (`{target_branch}`): `{cm_out[:260]}`",
                extracted_artifacts,
                cm_auth,
                provider if cm_auth else None,
                calls_made,
            )

        pr_out, pr_auth, pr_art = await self._safe_execute(
            tool_name=CREATE_PULL_REQUEST,
            tool_args={
                "owner": target.owner,
                "repo": target.repo,
                "title": "docs: add README.md",
                "head": target_branch,
                "base": base_branch,
                "body": "Automated documentation update generated by Documentation Agent.",
            },
            allowed_tools=allowed,
            auth_token=auth_token,
            user_has_oauth=user_has_oauth,
            provider=provider,
        )
        calls_made += 1
        commit_url = extract_github_url(cm_out)
        pr_url = extract_github_url(pr_out)
        final_artifact = {
            "id": f"{target.owner}/{target.repo}/README.md",
            "filename": "README.md",
            "content": doc_content,
            "language": "markdown",
            "owner": target.owner,
            "repo": target.repo,
            "branch": target_branch,
            "committed": True,
            **({"commit_url": commit_url} if commit_url else {}),
            **({"pr_url": pr_url} if pr_url else {}),
        }
        artifacts = [pr_art or cm_art or final_artifact]
        summary = self._format_pr_summary(
            owner=target.owner,
            repo=target.repo,
            branch=target_branch,
            base_branch=base_branch,
            commit_url=commit_url,
            pr_url=pr_url,
            raw_pr_output=pr_out,
        )
        return summary, artifacts, pr_auth, provider if pr_auth else None, calls_made

    @staticmethod
    def _resolve_drafted_markdown(
        *,
        raw_content: str,
        clean_content: str,
        extracted_artifacts: list[dict[str, Any]],
        messages: list[Any],
    ) -> str | None:
        if extracted_artifacts and extracted_artifacts[0].get("content"):
            return str(extracted_artifacts[0]["content"]).strip()

        for text in [raw_content, clean_content, *(str(getattr(m, "content", "") or "") for m in reversed(messages) if getattr(m, "type", None) == "ai")]:
            if not text:
                continue
            _, inline = extract_inline_artifacts(text)
            if inline and inline[0].get("content"):
                return str(inline[0]["content"]).strip()
            fence = _MARKDOWN_FENCE_RE.search(text)
            if fence and len(fence.group(1).strip()) >= 40:
                return fence.group(1).strip()
            stripped = text.strip()
            if stripped.startswith("# ") and len(stripped) >= 80 and "## Overview & Inspected Files" not in stripped:
                return stripped
        return None

    @staticmethod
    def _format_pr_summary(
        *,
        owner: str,
        repo: str,
        branch: str,
        base_branch: str,
        commit_url: str | None,
        pr_url: str | None,
        raw_pr_output: str,
    ) -> str:
        lines = [f"## Documentation PR Summary — `{owner}/{repo}`", ""]
        lines.append(f"- **File Committed:** `README.md` on branch `{branch}` (base `{base_branch}`)")
        if commit_url:
            lines.append(f"- **Commit:** {commit_url}")
        if pr_url:
            lines.append(f"- **Pull Request:** {pr_url}")
        elif raw_pr_output:
            lines.append(f"- **Pull Request Status:** `{raw_pr_output.splitlines()[0][:240]}`")
        return "\n".join(lines)

    def _should_continue(self, state: OrchestratorState) -> str:
        last_message = state["messages"][-1]
        if getattr(last_message, "tool_calls", None):
            return "doc_tools"
        return "__end__"
