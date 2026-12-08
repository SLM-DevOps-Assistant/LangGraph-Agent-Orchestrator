"""OpenAI-compatible asynchronous LLM / SLM client abstraction."""

from __future__ import annotations

import json
from typing import Any, Protocol

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from openai import AsyncOpenAI

from app.config import Settings
from app.core.errors import UpstreamServiceError
from app.core.logging import get_logger

logger = get_logger("infrastructure.llm_client")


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
        kwargs: dict[str, Any] = {
            "model": self._settings.llm_model,
            "messages": messages,
            "temperature": self._settings.llm_temperature if temperature is None else temperature,
            "max_tokens": self._settings.llm_max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        logger.debug(
            "LLM chat request | model=%s | messages=%d | tools=%d",
            self._settings.llm_model,
            len(messages),
            len(tools) if tools else 0,
        )

        try:
            response = await self._client.chat.completions.create(**kwargs)
        except Exception as exc:
            logger.error("LLM completion failed: %s", exc, exc_info=True)
            raise UpstreamServiceError("LLM", str(exc)) from exc

        choice = response.choices[0].message
        parsed_tool_calls: list[dict[str, Any]] = []

        for tc in choice.tool_calls or []:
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

            parsed_tool_calls.append(
                {
                    "id": tc.id,
                    "name": tc.function.name,
                    "args": args,
                }
            )

        return AIMessage(
            content=choice.content or "",
            tool_calls=parsed_tool_calls,
        )


def serialize_messages_for_openai(
    system_prompt: str,
    messages: list[BaseMessage],
) -> list[dict[str, Any]]:
    """
    Convert LangChain messages into OpenAI Chat Completions dicts, preserving
    tool_calls on assistant turns and tool_call_id on tool results.
    """
    serialized: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]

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
