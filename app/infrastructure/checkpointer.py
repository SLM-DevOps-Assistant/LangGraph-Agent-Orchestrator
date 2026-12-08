"""LangGraph checkpointer lifecycle management (Memory or Redis)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver

from app.config import Settings
from app.core.logging import get_logger

logger = get_logger("infrastructure.checkpointer")


@asynccontextmanager
async def create_checkpointer(settings: Settings) -> AsyncIterator[BaseCheckpointSaver]:
    """
    Yield an initialized LangGraph checkpointer based on configuration.

    - 'memory': Zero-dependency MemorySaver (ideal for local dev and unit/integration tests).
    - 'redis':  AsyncRedisSaver (production persistent multi-worker conversation state).
    """
    if settings.checkpointer_backend == "redis":
        from langgraph.checkpoint.redis.aio import AsyncRedisSaver

        logger.info("Connecting to Redis checkpointer at %s", settings.redis_url)
        async with AsyncRedisSaver.from_conn_string(settings.redis_url) as saver:
            await saver.asetup()
            logger.info("Redis checkpointer initialized")
            yield saver
            return

    logger.info("Using in-memory LangGraph checkpointer (MemorySaver)")
    yield MemorySaver()
