"""Async PostgreSQL repository for users, cross-device threads, messages, and audit logs."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

from sqlalchemy import (
    Boolean,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Integer,
    String,
    Text,
    delete,
    desc,
    func,
    select,
    update,
)
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.config import Settings
from app.core.logging import get_logger
from app.infrastructure.db_base import Base
from app.infrastructure.db_base import utcnow as _utcnow
from app.infrastructure.scan_repository import NullScanRepository, ScanRepository

logger = get_logger("infrastructure.database")


def _derive_title(prompt: str) -> str:
    cleaned = " ".join(prompt.strip().split())
    return cleaned if len(cleaned) <= 52 else f"{cleaned[:49]}…"


class UserRecord(Base):
    """Registered/authenticated user identity (e.g., canonical `github:<id>`)."""

    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    login: Mapped[str] = mapped_column(String(128), nullable=False)
    avatar_url: Mapped[str | None] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    last_login_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class UserSessionRecord(Base):
    """Server-side session registry supporting instant logout, replay blocking, and multi-device revocation."""

    __tablename__ = "user_sessions"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    user_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    user_agent: Mapped[str | None] = mapped_column(String(256), nullable=True)
    ip_address: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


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
    @property
    def scans(self) -> ScanRepository | NullScanRepository: ...
    async def upsert_user(self, *, user_id: str, login: str, avatar_url: str | None) -> None: ...
    async def create_session(
        self,
        *,
        sid: str,
        user_id: str,
        expires_at: datetime,
        user_agent: str | None = None,
        ip_address: str | None = None,
    ) -> None: ...
    async def is_session_active(self, sid: str) -> bool: ...
    async def revoke_session(self, sid: str) -> int: ...
    async def revoke_all_sessions(self, user_id: str) -> int: ...
    async def list_active_sessions(
        self, user_id: str, *, current_sid: str | None = None
    ) -> list[dict[str, Any]]: ...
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

    def __init__(self) -> None:
        self._scans = NullScanRepository()

    @property
    def enabled(self) -> bool:
        return False

    @property
    def scans(self) -> NullScanRepository:
        return self._scans

    async def upsert_user(self, *, user_id: str, login: str, avatar_url: str | None) -> None:
        return None

    async def create_session(self, **kwargs: Any) -> None:
        return None

    async def is_session_active(self, sid: str) -> bool:
        return True

    async def revoke_session(self, sid: str) -> int:
        return 0

    async def revoke_all_sessions(self, user_id: str) -> int:
        return 0

    async def list_active_sessions(
        self, user_id: str, *, current_sid: str | None = None
    ) -> list[dict[str, Any]]:
        return []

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
        self._scans = ScanRepository(self._session_factory)

    @property
    def enabled(self) -> bool:
        return True

    @property
    def scans(self) -> ScanRepository:
        return self._scans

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

    async def create_session(
        self,
        *,
        sid: str,
        user_id: str,
        expires_at: datetime,
        user_agent: str | None = None,
        ip_address: str | None = None,
    ) -> None:
        now = _utcnow()
        async with self._session_factory() as session:
            session.add(
                UserSessionRecord(
                    id=sid,
                    user_id=user_id,
                    user_agent=user_agent[:256] if user_agent else None,
                    ip_address=ip_address[:64] if ip_address else None,
                    created_at=now,
                    last_seen_at=now,
                    expires_at=expires_at,
                    revoked_at=None,
                )
            )
            await session.commit()

    async def is_session_active(self, sid: str) -> bool:
        if not sid:
            return False
        now = _utcnow()
        async with self._session_factory() as session:
            record = await session.get(UserSessionRecord, sid)
            if record is None or record.revoked_at is not None:
                return False
            exp = record.expires_at
            if exp.tzinfo is None:
                exp = exp.replace(tzinfo=UTC)
            if exp <= now:
                return False
            last_seen = record.last_seen_at
            if last_seen.tzinfo is None:
                last_seen = last_seen.replace(tzinfo=UTC)
            if now - last_seen > timedelta(seconds=60):
                record.last_seen_at = now
                await session.commit()
            return True

    async def revoke_session(self, sid: str) -> int:
        """Revoke one session by `sid` and return remaining active session count for its user."""
        if not sid:
            return 0
        now = _utcnow()
        async with self._session_factory() as session:
            record = await session.get(UserSessionRecord, sid)
            if record is None:
                return 0
            user_id = record.user_id
            if record.revoked_at is None:
                record.revoked_at = now
                await session.commit()
            count_res = await session.execute(
                select(func.count(UserSessionRecord.id)).where(
                    UserSessionRecord.user_id == user_id,
                    UserSessionRecord.revoked_at.is_(None),
                    UserSessionRecord.expires_at > now,
                )
            )
            return int(count_res.scalar() or 0)

    async def revoke_all_sessions(self, user_id: str) -> int:
        """Revoke all active sessions for `user_id` and return number of revoked rows."""
        now = _utcnow()
        async with self._session_factory() as session:
            res = await session.execute(
                update(UserSessionRecord)
                .where(
                    UserSessionRecord.user_id == user_id,
                    UserSessionRecord.revoked_at.is_(None),
                )
                .values(revoked_at=now)
            )
            await session.commit()
            return int(res.rowcount or 0)

    async def list_active_sessions(
        self, user_id: str, *, current_sid: str | None = None
    ) -> list[dict[str, Any]]:
        now = _utcnow()
        async with self._session_factory() as session:
            result = await session.execute(
                select(UserSessionRecord)
                .where(
                    UserSessionRecord.user_id == user_id,
                    UserSessionRecord.revoked_at.is_(None),
                    UserSessionRecord.expires_at > now,
                )
                .order_by(desc(UserSessionRecord.last_seen_at))
            )
            rows = []
            for s in result.scalars().all():
                rows.append(
                    {
                        "session_id": f"{s.id[:8]}…",
                        "is_current": bool(current_sid and s.id == current_sid),
                        "user_agent": s.user_agent,
                        "ip_address": s.ip_address,
                        "created_at": s.created_at.isoformat(),
                        "last_seen_at": s.last_seen_at.isoformat(),
                        "expires_at": s.expires_at.isoformat(),
                    }
                )
            return rows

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
    """Yield initialized PostgreSQL repository when configured, retrying briefly while DB boots."""
    dsn = settings.resolved_database_url
    if not dsn:
        logger.info("DATABASE_URL unset; relational persistence disabled")
        yield NullDatabase()
        return

    logger.info("Initializing PostgreSQL repository")
    db = PostgresDatabase(dsn, echo=settings.database_echo)
    for attempt in range(1, 16):
        try:
            await db.init_schema()
            break
        except Exception as exc:
            if attempt == 15:
                await db.close()
                raise
            logger.warning("Waiting for PostgreSQL (%d/15): %s", attempt, exc)
            await asyncio.sleep(1.0)
    logger.info("PostgreSQL schema ready")
    try:
        yield db
    finally:
        await db.close()

