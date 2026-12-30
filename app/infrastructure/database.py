"""Async PostgreSQL repository for users, cross-device threads, messages, and audit logs."""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Protocol

from sqlalchemy import (
    Boolean,
    DateTime,
    ForeignKeyConstraint,
    Integer,
    String,
    Text,
    delete,
    desc,
    select,
)
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from app.config import Settings
from app.core.logging import get_logger

logger = get_logger("infrastructure.database")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _derive_title(prompt: str) -> str:
    cleaned = " ".join(prompt.strip().split())
    return cleaned if len(cleaned) <= 52 else f"{cleaned[:49]}…"


class Base(DeclarativeBase):
    """Declarative base for orchestrator relational models."""


class UserRecord(Base):
    """Registered/authenticated user identity (e.g., canonical `github:<id>`)."""

    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    login: Mapped[str] = mapped_column(String(128), nullable=False)
    avatar_url: Mapped[str | None] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    last_login_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class ThreadRecord(Base):
    """Per-user conversation thread scoped by composite `(user_id, id)` primary key."""

    __tablename__ = "threads"

    user_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    title: Mapped[str] = mapped_column(String(160), nullable=False, default="New chat")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, index=True
    )


class MessageRecord(Base):
    """Ordered user/assistant messages and artifacts belonging to a thread."""

    __tablename__ = "messages"
    __table_args__ = (
        ForeignKeyConstraint(
            ["user_id", "thread_id"],
            ["threads.user_id", "threads.id"],
            ondelete="CASCADE",
        ),
    )

    seq: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    client_id: Mapped[str] = mapped_column(String(128), nullable=False)
    user_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    thread_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    role: Mapped[str] = mapped_column(String(24), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    agent: Mapped[str | None] = mapped_column(String(64), nullable=True)
    routing_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    tool_calls_made: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    auth_required: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    auth_provider: Mapped[str | None] = mapped_column(String(32), nullable=True)
    artifacts_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str | None] = mapped_column(String(24), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class AuditLogRecord(Base):
    """Immutable user & LLMOps audit trail (auth events, agent runs, latency, PR commits)."""

    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    event_type: Mapped[str] = mapped_column(String(48), nullable=False, index=True)
    thread_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    selected_agent: Mapped[str | None] = mapped_column(String(64), nullable=True)
    prompt_preview: Mapped[str | None] = mapped_column(String(280), nullable=True)
    tool_calls_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    status_code: Mapped[int] = mapped_column(Integer, nullable=False, default=200)
    detail: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, index=True
    )


class DatabaseProtocol(Protocol):
    """Interface for relational persistence (Postgres in cloud/github mode, Null locally)."""

    @property
    def enabled(self) -> bool: ...
    async def upsert_user(self, *, user_id: str, login: str, avatar_url: str | None) -> None: ...
    async def append_chat_turn(
        self,
        *,
        user_id: str,
        thread_id: str,
        prompt: str,
        response: str,
        selected_agent: str,
        routing_reason: str,
        tool_calls_made: int,
        auth_required: bool,
        auth_provider: str | None,
        artifacts: list[dict[str, Any]],
    ) -> None: ...
    async def list_threads(self, user_id: str, *, limit: int = 50) -> list[dict[str, Any]]: ...
    async def get_thread(self, user_id: str, thread_id: str) -> dict[str, Any] | None: ...
    async def delete_thread(self, user_id: str, thread_id: str) -> bool: ...
    async def record_audit(
        self,
        *,
        user_id: str | None,
        event_type: str,
        thread_id: str | None = None,
        selected_agent: str | None = None,
        prompt_preview: str | None = None,
        tool_calls_count: int = 0,
        latency_ms: int | None = None,
        status_code: int = 200,
        detail: str | None = None,
    ) -> None: ...
    async def list_audit_logs(self, user_id: str, *, limit: int = 50) -> list[dict[str, Any]]: ...


class NullDatabase:
    """No-op database used when `DATABASE_URL` is unset (e.g., local AUTH_MODE=none)."""

    @property
    def enabled(self) -> bool:
        return False

    async def upsert_user(self, *, user_id: str, login: str, avatar_url: str | None) -> None:
        return None

    async def append_chat_turn(self, **kwargs: Any) -> None:
        return None

    async def list_threads(self, user_id: str, *, limit: int = 50) -> list[dict[str, Any]]:
        return []

    async def get_thread(self, user_id: str, thread_id: str) -> dict[str, Any] | None:
        return None

    async def delete_thread(self, user_id: str, thread_id: str) -> bool:
        return False

    async def record_audit(self, **kwargs: Any) -> None:
        return None

    async def list_audit_logs(self, user_id: str, *, limit: int = 50) -> list[dict[str, Any]]:
        return []


def _serialize_message(msg: MessageRecord) -> dict[str, Any]:
    artifacts: list[dict[str, Any]] | None = None
    if msg.artifacts_json:
        try:
            parsed = json.loads(msg.artifacts_json)
            if isinstance(parsed, list) and parsed:
                artifacts = parsed
        except Exception:
            artifacts = None

    payload: dict[str, Any] = {
        "id": msg.client_id,
        "role": msg.role,
        "content": msg.content,
        "createdAt": int(msg.created_at.timestamp() * 1000),
    }
    if msg.agent:
        payload["agent"] = msg.agent
    if msg.routing_reason:
        payload["routingReason"] = msg.routing_reason
    if msg.tool_calls_made:
        payload["toolCalls"] = msg.tool_calls_made
    if msg.auth_required:
        payload["authRequired"] = True
    if msg.auth_provider:
        payload["authProvider"] = msg.auth_provider
    if artifacts:
        payload["artifacts"] = artifacts
    if msg.status:
        payload["status"] = msg.status
    return payload


class PostgresDatabase:
    """Async SQLAlchemy repository backed by PostgreSQL (or SQLite for isolated tests)."""

    def __init__(self, dsn: str, *, echo: bool = False) -> None:
        self._engine: AsyncEngine = create_async_engine(dsn, echo=echo, pool_pre_ping=True)
        self._session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
            self._engine, expire_on_commit=False
        )

    @property
    def enabled(self) -> bool:
        return True

    async def init_schema(self) -> None:
        """Create missing database tables idempotently at startup."""
        async with self._engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    async def close(self) -> None:
        await self._engine.dispose()

    async def upsert_user(self, *, user_id: str, login: str, avatar_url: str | None) -> None:
        now = _utcnow()
        async with self._session_factory() as session:
            existing = await session.get(UserRecord, user_id)
            if existing is None:
                session.add(
                    UserRecord(
                        id=user_id,
                        login=login,
                        avatar_url=avatar_url,
                        created_at=now,
                        last_login_at=now,
                    )
                )
            else:
                existing.login = login
                existing.avatar_url = avatar_url
                existing.last_login_at = now
            await session.commit()

    async def append_chat_turn(
        self,
        *,
        user_id: str,
        thread_id: str,
        prompt: str,
        response: str,
        selected_agent: str,
        routing_reason: str,
        tool_calls_made: int,
        auth_required: bool,
        auth_provider: str | None,
        artifacts: list[dict[str, Any]],
    ) -> None:
        now = _utcnow()
        async with self._session_factory() as session:
            thread = await session.get(ThreadRecord, (user_id, thread_id))
            if thread is None:
                thread = ThreadRecord(
                    user_id=user_id,
                    id=thread_id,
                    title=_derive_title(prompt),
                    created_at=now,
                    updated_at=now,
                )
                session.add(thread)
                await session.flush()
            else:
                if thread.title == "New chat":
                    thread.title = _derive_title(prompt)
                thread.updated_at = now

            session.add(
                MessageRecord(
                    client_id=str(uuid.uuid4()),
                    user_id=user_id,
                    thread_id=thread_id,
                    role="user",
                    content=prompt,
                    created_at=now,
                )
            )
            session.add(
                MessageRecord(
                    client_id=str(uuid.uuid4()),
                    user_id=user_id,
                    thread_id=thread_id,
                    role="assistant",
                    content=response,
                    agent=selected_agent,
                    routing_reason=routing_reason or None,
                    tool_calls_made=tool_calls_made,
                    auth_required=auth_required,
                    auth_provider=auth_provider,
                    artifacts_json=json.dumps(artifacts) if artifacts else None,
                    created_at=now,
                )
            )
            await session.commit()

    async def list_threads(self, user_id: str, *, limit: int = 50) -> list[dict[str, Any]]:
        async with self._session_factory() as session:
            threads_result = await session.execute(
                select(ThreadRecord)
                .where(ThreadRecord.user_id == user_id)
                .order_by(desc(ThreadRecord.updated_at))
                .limit(limit)
            )
            threads = list(threads_result.scalars().all())
            if not threads:
                return []

            thread_ids = [t.id for t in threads]
            msgs_result = await session.execute(
                select(MessageRecord)
                .where(
                    MessageRecord.user_id == user_id,
                    MessageRecord.thread_id.in_(thread_ids),
                )
                .order_by(MessageRecord.seq.asc())
            )
            grouped: dict[str, list[dict[str, Any]]] = {tid: [] for tid in thread_ids}
            for msg in msgs_result.scalars().all():
                grouped.setdefault(msg.thread_id, []).append(_serialize_message(msg))

            return [
                {
                    "id": t.id,
                    "title": t.title,
                    "messages": grouped.get(t.id, []),
                    "createdAt": int(t.created_at.timestamp() * 1000),
                    "updatedAt": int(t.updated_at.timestamp() * 1000),
                }
                for t in threads
            ]

    async def get_thread(self, user_id: str, thread_id: str) -> dict[str, Any] | None:
        async with self._session_factory() as session:
            thread = await session.get(ThreadRecord, (user_id, thread_id))
            if thread is None:
                return None
            msgs_result = await session.execute(
                select(MessageRecord)
                .where(MessageRecord.user_id == user_id, MessageRecord.thread_id == thread_id)
                .order_by(MessageRecord.seq.asc())
            )
            return {
                "id": thread.id,
                "title": thread.title,
                "messages": [_serialize_message(m) for m in msgs_result.scalars().all()],
                "createdAt": int(thread.created_at.timestamp() * 1000),
                "updatedAt": int(thread.updated_at.timestamp() * 1000),
            }

    async def delete_thread(self, user_id: str, thread_id: str) -> bool:
        async with self._session_factory() as session:
            res = await session.execute(
                delete(ThreadRecord).where(
                    ThreadRecord.user_id == user_id, ThreadRecord.id == thread_id
                )
            )
            await session.commit()
            return bool(res.rowcount and res.rowcount > 0)

    async def record_audit(
        self,
        *,
        user_id: str | None,
        event_type: str,
        thread_id: str | None = None,
        selected_agent: str | None = None,
        prompt_preview: str | None = None,
        tool_calls_count: int = 0,
        latency_ms: int | None = None,
        status_code: int = 200,
        detail: str | None = None,
    ) -> None:
        async with self._session_factory() as session:
            session.add(
                AuditLogRecord(
                    user_id=user_id,
                    event_type=event_type,
                    thread_id=thread_id,
                    selected_agent=selected_agent,
                    prompt_preview=prompt_preview[:280] if prompt_preview else None,
                    tool_calls_count=tool_calls_count,
                    latency_ms=latency_ms,
                    status_code=status_code,
                    detail=detail,
                    created_at=_utcnow(),
                )
            )
            await session.commit()

    async def list_audit_logs(self, user_id: str, *, limit: int = 50) -> list[dict[str, Any]]:
        async with self._session_factory() as session:
            result = await session.execute(
                select(AuditLogRecord)
                .where(AuditLogRecord.user_id == user_id)
                .order_by(desc(AuditLogRecord.created_at), desc(AuditLogRecord.id))
                .limit(limit)
            )
            return [
                {
                    "id": row.id,
                    "user_id": row.user_id,
                    "event_type": row.event_type,
                    "thread_id": row.thread_id,
                    "selected_agent": row.selected_agent,
                    "prompt_preview": row.prompt_preview,
                    "tool_calls_count": row.tool_calls_count,
                    "latency_ms": row.latency_ms,
                    "status_code": row.status_code,
                    "detail": row.detail,
                    "created_at": row.created_at.isoformat(),
                }
                for row in result.scalars().all()
            ]


@asynccontextmanager
async def create_database(settings: Settings) -> AsyncIterator[DatabaseProtocol]:
    """Yield initialized PostgreSQL repository when `DATABASE_URL` is configured, else NullDatabase."""
    dsn = settings.database_url.strip()
    if not dsn:
        logger.info("DATABASE_URL unset; relational persistence disabled")
        yield NullDatabase()
        return

    logger.info("Initializing PostgreSQL repository")
    db = PostgresDatabase(dsn, echo=settings.database_echo)
    await db.init_schema()
    logger.info("PostgreSQL schema ready")
    try:
        yield db
    finally:
        await db.close()

