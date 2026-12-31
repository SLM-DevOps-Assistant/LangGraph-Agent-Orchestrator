"""OpenAI-compatible asynchronous LLM / SLM client abstraction."""

from __future__ import annotations

import json
import re
from typing import Any, Protocol

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from openai import AsyncOpenAI

from app.config import Settings
from app.core.errors import UpstreamServiceError
from app.core.logging import get_logger
from app.infrastructure.streaming import get_stream_emitter
from app.security.prompt_guard import UNTRUSTED_DATA_SECURITY_POLICY

logger = get_logger("infrastructure.llm_client")

_LEAKED_TOOL_MARKUP_RE = re.compile(
    r"<\s*[|｜]\s*DSML\s*[|｜]|<function_calls>|<tool_call>",
    re.IGNORECASE,
)
_STRIP_DSML_BLOCK_RE = re.compile(
    r"<\s*[|｜]\s*DSML\s*[|｜].*",
    re.DOTALL | re.IGNORECASE,
)
_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)

FINAL_SYNTHESIS_DIRECTIVE = (
    "Tool call budget has been reached. Do NOT invoke any more tools and do NOT output "
    "any DSML, XML, or JSON tool-call syntax. Provide your complete, well-structured final "
    "Markdown answer now using all the information already collected."
)


class LLMClientProtocol(Protocol):
    """Protocol for LLM providers so agents and routers remain testable and decoupled."""

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> AIMessage: ...


class OpenAICompatibleLLMClient:
    """
    Async client targeting any OpenAI-compatible chat completions endpoint.

    Works seamlessly with:
      - Local Mock SLM (http://localhost:8080/v1)
      - Self-hosted vLLM / TGI / Ollama serving fine-tuned Qwen or Phi SLMs
      - External APIs (DeepSeek, OpenRouter, OpenAI)
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client = AsyncOpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            timeout=settings.llm_timeout_seconds,
        )

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> AIMessage:
        """Execute a chat completion request and map the result to a LangChain AIMessage."""
        bounded_messages = _compact_messages_to_budget(messages, max_chars=11000)
        kwargs: dict[str, Any] = {
            "model": self._settings.llm_model,
            "messages": bounded_messages,
            "temperature": self._settings.llm_temperature if temperature is None else temperature,
            "max_tokens": self._settings.llm_max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        logger.debug(
            "LLM chat request | model=%s | messages=%d | tools=%d",
            self._settings.llm_model,
            len(bounded_messages),
            len(tools) if tools else 0,
        )

        emitter = get_stream_emitter()
        should_stream = emitter is not None and not emitter.suppress_tokens

        try:
            if should_stream:
                content, parsed_tool_calls = await self._stream_completion(kwargs, emitter)
            else:
                response = await self._client.chat.completions.create(**kwargs)
                choice = response.choices[0].message
                content = choice.content or ""
                parsed_tool_calls = self._parse_tool_calls(choice.tool_calls or [])
        except Exception as exc:
            if "maximum context length" in str(exc).lower():
                logger.warning("LLM context limit exceeded; compacting tool messages and retrying once.")
                kwargs["messages"] = _compact_messages_to_budget(messages, max_chars=6500)
                try:
                    response = await self._client.chat.completions.create(**kwargs)
                    choice = response.choices[0].message
                    content = choice.content or ""
                    parsed_tool_calls = self._parse_tool_calls(choice.tool_calls or [])
                except Exception as retry_exc:
                    logger.error("LLM completion retry failed: %s", retry_exc, exc_info=True)
                    raise UpstreamServiceError("LLM", str(retry_exc)) from retry_exc
            else:
                logger.error("LLM completion failed: %s", exc, exc_info=True)
                raise UpstreamServiceError("LLM", str(exc)) from exc

        # Compact SLMs (e.g. Qwen2.5-Coder QLoRA) may emit tool calls as `<tool_call>` or fenced JSON
        if tools and not parsed_tool_calls and content:
            recovered = self._extract_inline_tool_calls(content, tools)
            if recovered:
                parsed_tool_calls = recovered
                content = ""

        # Guard against SLMs/DeepSeek leaking raw `<｜DSML｜...>` tool-call markup into plain text
        # when tools are disabled (e.g., after exhausting the per-run tool budget).
        if not parsed_tool_calls and _LEAKED_TOOL_MARKUP_RE.search(content):
            logger.warning(
                "LLM leaked raw tool-call markup into text response; retrying final synthesis without tools."
            )
            recovery_messages = [
                *messages,
                {"role": "user", "content": FINAL_SYNTHESIS_DIRECTIVE},
            ]
            recovery_kwargs: dict[str, Any] = {
                "model": self._settings.llm_model,
                "messages": recovery_messages,
                "temperature": self._settings.llm_temperature if temperature is None else temperature,
                "max_tokens": self._settings.llm_max_tokens,
            }
            try:
                rec_resp = await self._client.chat.completions.create(**recovery_kwargs)
                rec_content = rec_resp.choices[0].message.content or ""
                if rec_content and not _LEAKED_TOOL_MARKUP_RE.search(rec_content):
                    content = rec_content
                else:
                    content = _STRIP_DSML_BLOCK_RE.sub("", rec_content or content).strip()
            except Exception as exc:
                logger.warning("DSML recovery call failed (%s); stripping raw markup.", exc)
                content = _STRIP_DSML_BLOCK_RE.sub("", content).strip()

        return AIMessage(
            content=content,
            tool_calls=parsed_tool_calls,
        )

    @staticmethod
    def _extract_inline_tool_calls(
        content: str,
        tools: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Recover tool calls emitted as `<tool_call>` or JSON blocks against the tool allow-list."""
        allowed_names = {
            str(t["function"]["name"])
            for t in tools
            if isinstance(t, dict) and isinstance(t.get("function"), dict) and t["function"].get("name")
        }
        if not allowed_names:
            return []

        candidates: list[str] = _TOOL_CALL_TAG_RE.findall(content)
        if not candidates:
            candidates = _JSON_FENCE_RE.findall(content)
        if not candidates:
            stripped = content.strip()
            if stripped.startswith("{") and stripped.endswith("}"):
                candidates = [stripped]

        recovered: list[dict[str, Any]] = []
        for idx, raw_candidate in enumerate(candidates):
            try:
                obj = json.loads(raw_candidate.strip())
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            fn_field = obj.get("function")
            if isinstance(fn_field, dict):
                name = fn_field.get("name")
                raw_args = fn_field.get("arguments", fn_field.get("args", {}))
            else:
                name = obj.get("name") or (fn_field if isinstance(fn_field, str) else None)
                raw_args = obj.get("arguments", obj.get("args", {}))

            if isinstance(raw_args, str):
                try:
                    raw_args = json.loads(raw_args) if raw_args.strip() else {}
                except json.JSONDecodeError:
                    continue

            if isinstance(name, str) and name in allowed_names and isinstance(raw_args, dict):
                recovered.append(
                    {
                        "id": f"call_slm_{idx}",
                        "name": name,
                        "args": raw_args,
                    }
                )
        return recovered

    @staticmethod
    def _parse_tool_calls(raw_calls: list[Any]) -> list[dict[str, Any]]:
        parsed: list[dict[str, Any]] = []
        for tc in raw_calls:
            raw_args = tc.function.arguments
            if isinstance(raw_args, str):
                try:
                    args = json.loads(raw_args) if raw_args.strip() else {}
                except json.JSONDecodeError:
                    args = {"raw_arguments": raw_args}
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                args = {}

            parsed.append(
                {
                    "id": tc.id,
                    "name": tc.function.name,
                    "args": args,
                }
            )
        return parsed

    async def _stream_completion(
        self,
        kwargs: dict[str, Any],
        emitter: Any,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Stream token deltas live while safely hiding XML `<document_artifact>` and DSML blocks."""
        stream = await self._client.chat.completions.create(**kwargs, stream=True)
        content_parts: list[str] = []
        tool_acc: dict[int, dict[str, str]] = {}

        pending = ""
        in_artifact = False
        suppress_rest = False
        has_tools = bool(kwargs.get("tools"))
        leading_buffer = ""
        buffering_tool_probe = has_tools

        async for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta

            if delta.tool_calls:
                for tc in delta.tool_calls:
                    idx = tc.index if tc.index is not None else 0
                    slot = tool_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                    if tc.id:
                        slot["id"] = tc.id
                    if tc.function and tc.function.name:
                        slot["name"] += tc.function.name
                    if tc.function and tc.function.arguments:
                        slot["arguments"] += tc.function.arguments

            if delta.content:
                content_parts.append(delta.content)
                if suppress_rest:
                    continue

                if buffering_tool_probe:
                    leading_buffer += delta.content
                    stripped_lead = leading_buffer.lstrip()
                    if not stripped_lead:
                        continue
                    looks_like_tool = stripped_lead.startswith(("<tool_call>", "```", "{"))
                    if looks_like_tool and len(leading_buffer) < 1024:
                        continue
                    buffering_tool_probe = False
                    if looks_like_tool and self._extract_inline_tool_calls(
                        leading_buffer, kwargs["tools"]
                    ):
                        suppress_rest = True
                        leading_buffer = ""
                        continue
                    pending += leading_buffer
                    leading_buffer = ""
                else:
                    pending += delta.content

                if _LEAKED_TOOL_MARKUP_RE.search(pending):
                    suppress_rest = True
                    pending = ""
                    continue

                if in_artifact:
                    end_idx = pending.lower().find("</document_artifact>")
                    if end_idx != -1:
                        pending = pending[end_idx + len("</document_artifact>") :]
                        in_artifact = False
                    else:
                        # Keep only tail needed to detect closing tag
                        if len(pending) > 32:
                            pending = pending[-32:]
                        continue

                start_idx = pending.lower().find("<document_artifact")
                if start_idx != -1:
                    before = pending[:start_idx]
                    if before:
                        emitter.emit_delta(before)
                    emitter.emit_status("Preparing interactive file preview", stage="artifact")
                    pending = pending[start_idx:]
                    in_artifact = True
                    continue

                # Hold back potential partial `<document_artifact` or `<｜DSML｜` prefix
                lt_idx = pending.rfind("<")
                if lt_idx != -1 and len(pending) - lt_idx < 24:
                    safe = pending[:lt_idx]
                    if safe:
                        emitter.emit_delta(safe)
                    pending = pending[lt_idx:]
                else:
                    emitter.emit_delta(pending)
                    pending = ""

        if buffering_tool_probe and leading_buffer:
            if self._extract_inline_tool_calls(leading_buffer, kwargs.get("tools") or []):
                leading_buffer = ""
            else:
                pending += leading_buffer
                leading_buffer = ""

        if pending and not in_artifact and not suppress_rest:
            emitter.emit_delta(pending)

        parsed_tool_calls: list[dict[str, Any]] = []
        for idx in sorted(tool_acc.keys()):
            slot = tool_acc[idx]
            raw_args = slot["arguments"]
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                args = {"raw_arguments": raw_args}
            parsed_tool_calls.append(
                {
                    "id": slot["id"] or f"call_{idx}",
                    "name": slot["name"],
                    "args": args,
                }
            )

        return "".join(content_parts), parsed_tool_calls


def serialize_messages_for_openai(
    system_prompt: str,
    messages: list[BaseMessage],
) -> list[dict[str, Any]]:
    """
    Convert LangChain messages into OpenAI Chat Completions dicts, preserving
    tool_calls on assistant turns and tool_call_id on tool results.
    """
    effective_system_prompt = (
        system_prompt
        if "[SECURITY POLICY" in system_prompt
        else f"{system_prompt}{UNTRUSTED_DATA_SECURITY_POLICY}"
    )
    serialized: list[dict[str, Any]] = [{"role": "system", "content": effective_system_prompt}]

    for msg in messages:
        if isinstance(msg, SystemMessage):
            serialized.append({"role": "system", "content": str(msg.content)})
        elif isinstance(msg, HumanMessage):
            serialized.append({"role": "user", "content": str(msg.content)})
        elif isinstance(msg, AIMessage):
            entry: dict[str, Any] = {
                "role": "assistant",
                "content": str(msg.content) if msg.content else None,
            }
            if msg.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": json.dumps(tc["args"]),
                        },
                    }
                    for tc in msg.tool_calls
                ]
            serialized.append(entry)
        elif isinstance(msg, ToolMessage):
            serialized.append(
                {
                    "role": "tool",
                    "tool_call_id": msg.tool_call_id,
                    "content": str(msg.content),
                }
            )
        else:
            serialized.append({"role": "user", "content": str(msg.content)})

    return serialized


def _compact_messages_to_budget(
    messages: list[dict[str, Any]],
    *,
    max_chars: int = 11000,
) -> list[dict[str, Any]]:
    """
    Bound cumulative prompt characters so compact-context SLMs (e.g. 8192 tokens)
    never overflow when multiple MCP/Trivy/file tools or long threads accumulate.
    """
    total = sum(len(str(m.get("content") or "")) for m in messages)
    if total <= max_chars:
        return messages

    compacted = [dict(m) for m in messages]
    tool_indices = [i for i, m in enumerate(compacted) if m.get("role") == "tool"]
    if tool_indices:
        non_tool_chars = sum(
            len(str(m.get("content") or "")) for m in compacted if m.get("role") != "tool"
        )
        remaining_for_tools = max(1200, max_chars - non_tool_chars)
        per_tool_cap = max(300, remaining_for_tools // len(tool_indices))
        for idx in tool_indices:
            raw = str(compacted[idx].get("content") or "")
            if len(raw) > per_tool_cap:
                compacted[idx]["content"] = (
                    raw[: per_tool_cap - 45] + "\n... [truncated to fit model context]"
                )

    total = sum(len(str(m.get("content") or "")) for m in compacted)
    if total > max_chars and len(compacted) > 3:
        # Trim middle historical turns while preserving system prompt and latest turn
        for idx in range(1, len(compacted) - 2):
            if total <= max_chars:
                break
            raw = str(compacted[idx].get("content") or "")
            if len(raw) > 500:
                compacted[idx]["content"] = raw[:360] + "\n... [earlier turn trimmed]"
                total -= len(raw) - len(compacted[idx]["content"])
    return compacted
