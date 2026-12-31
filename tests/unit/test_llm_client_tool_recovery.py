"""Unit tests for inline SLM tool-call recovery (streaming and non-streaming)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.config import Settings
from app.infrastructure.llm_client import OpenAICompatibleLLMClient
from app.infrastructure.streaming import StreamEmitter, bind_stream_emitter

_SAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_repository_tree",
            "description": "List repository files.",
            "parameters": {"type": "object", "properties": {"owner": {"type": "string"}}},
        },
    }
]


@pytest.mark.asyncio
async def test_chat_recovers_fenced_json_tool_call_from_slm() -> None:
    client = OpenAICompatibleLLMClient(
        Settings(llm_base_url="http://127.0.0.1:18080/v1", llm_api_key="test", llm_model="forge")
    )
    fake_msg = SimpleNamespace(
        content='```json\n{"name": "get_repository_tree", "arguments": {"owner": "zerotrust-mlops"}}\n```',
        tool_calls=None,
    )
    fake_resp = SimpleNamespace(choices=[SimpleNamespace(message=fake_msg)])
    client._client = MagicMock()
    client._client.chat.completions.create = AsyncMock(return_value=fake_resp)

    reply = await client.chat([{"role": "user", "content": "list files"}], tools=_SAMPLE_TOOLS)
    assert reply.content == ""
    assert reply.tool_calls == [
        {
            "id": "call_slm_0",
            "name": "get_repository_tree",
            "args": {"owner": "zerotrust-mlops"},
            "type": "tool_call",
        }
    ]


def test_extract_inline_tool_calls_ignores_disallowed_tool_names() -> None:
    content = '<tool_call>\n{"name": "delete_everything", "arguments": {}}\n</tool_call>'
    assert OpenAICompatibleLLMClient._extract_inline_tool_calls(content, _SAMPLE_TOOLS) == []


@pytest.mark.asyncio
async def test_streaming_suppresses_inline_tool_call_json_and_recovers_call() -> None:
    client = OpenAICompatibleLLMClient(
        Settings(llm_base_url="http://127.0.0.1:18080/v1", llm_api_key="test", llm_model="forge")
    )

    chunks = [
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(tool_calls=None, content="```json\n"))]),
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        tool_calls=None,
                        content='{"name": "get_repository_tree", "arguments": {"owner": "org"}}',
                    )
                )
            ]
        ),
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(tool_calls=None, content="\n```"))]),
    ]

    async def fake_stream():
        for ch in chunks:
            yield ch

    client._client = MagicMock()
    client._client.chat.completions.create = AsyncMock(return_value=fake_stream())

    emitter = StreamEmitter()
    with bind_stream_emitter(emitter):
        reply = await client.chat([{"role": "user", "content": "list files"}], tools=_SAMPLE_TOOLS)
        emitter.close()

    events = []
    while not emitter.queue.empty():
        ev = emitter.queue.get_nowait()
        if ev is not None:
            events.append(ev)

    assert not any(ev["event"] == "delta" for ev in events)
    assert reply.content == ""
    assert reply.tool_calls == [
        {
            "id": "call_slm_0",
            "name": "get_repository_tree",
            "args": {"owner": "org"},
            "type": "tool_call",
        }
    ]


@pytest.mark.asyncio
async def test_streaming_flushes_normal_prose_even_when_tools_provided() -> None:
    client = OpenAICompatibleLLMClient(
        Settings(llm_base_url="http://127.0.0.1:18080/v1", llm_api_key="test", llm_model="forge")
    )

    chunks = [
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(tool_calls=None, content="Hello "))]),
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(tool_calls=None, content="world!"))]),
    ]

    async def fake_stream():
        for ch in chunks:
            yield ch

    client._client = MagicMock()
    client._client.chat.completions.create = AsyncMock(return_value=fake_stream())

    emitter = StreamEmitter()
    with bind_stream_emitter(emitter):
        reply = await client.chat([{"role": "user", "content": "hi"}], tools=_SAMPLE_TOOLS)
        emitter.close()

    deltas = []
    while not emitter.queue.empty():
        ev = emitter.queue.get_nowait()
        if ev is not None and ev["event"] == "delta":
            deltas.append(ev["data"]["content"])

    assert "".join(deltas) == "Hello world!"
    assert reply.content == "Hello world!"
    assert reply.tool_calls == []
