"""PostgreSQL models and repository for GitHub App installations, monitored repos, and Trivy scan runs."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    delete,
    desc,
    select,
)
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import Mapped, mapped_column

from app.infrastructure.db_base import Base, utcnow


class GitHubInstallationRecord(Base):
    """Per-user GitHub App installation mapping used to mint 1-hour repo-scoped tokens."""

    __tablename__ = "github_installations"
    __table_args__ = (
        UniqueConstraint("user_id", "installation_id", name="uq_user_github_installation"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    installation_id: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    account_login: Mapped[str] = mapped_column(String(128), nullable=False)
    account_type: Mapped[str] = mapped_column(String(32), nullable=False, default="User")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class MonitoredRepoRecord(Base):
    """Repository enrolled in automated periodic Trivy security scanning."""

    __tablename__ = "monitored_repositories"
    __table_args__ = (
        UniqueConstraint("user_id", "repo_url", "branch", name="uq_user_repo_branch"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    repo_url: Mapped[str] = mapped_column(String(512), nullable=False)
    branch: Mapped[str] = mapped_column(String(128), nullable=False, default="main")
    installation_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, index=True)
    scan_interval_minutes: Mapped[int] = mapped_column(Integer, nullable=False, default=360)
    scanners_json: Mapped[str] = mapped_column(
        Text, nullable=False, default='["vuln","misconfig","secret"]'
    )
    last_etag: Mapped[str | None] = mapped_column(String(256), nullable=True)
    last_commit_sha: Mapped[str | None] = mapped_column(String(64), nullable=True)
    last_db_updated_at: Mapped[str | None] = mapped_column(String(64), nullable=True)
    last_status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending")
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    last_scanned_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    next_scan_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, index=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ScanRunRecord(Base):
    """Individual security scan execution with CVE diff, report, and proposed solutions."""

    __tablename__ = "scan_runs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: str(uuid.uuid4()))
    repo_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("monitored_repositories.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    user_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    trigger_type: Mapped[str] = mapped_column(String(24), nullable=False, default="scheduled")
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="queued", index=True)
    commit_sha: Mapped[str | None] = mapped_column(String(64), nullable=True)
    trivy_db_updated_at: Mapped[str | None] = mapped_column(String(64), nullable=True)
    findings_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    new_findings_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    fixed_findings_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    counts_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    findings_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    new_findings_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    fixed_findings_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    report_markdown: Mapped[str] = mapped_column(Text, nullable=False, default="")
    solutions_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


def _json_load(raw: str | None, fallback: Any) -> Any:
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except ValueError:
        return fallback


def _iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    aware = dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    return aware.isoformat()


def serialize_installation(row: GitHubInstallationRecord) -> dict[str, Any]:
    return {
        "id": row.id,
        "installation_id": row.installation_id,
        "account_login": row.account_login,
        "account_type": row.account_type,
        "created_at": _iso(row.created_at),
        "updated_at": _iso(row.updated_at),
    }


def serialize_repo(
    row: MonitoredRepoRecord,
    *,
    latest_scan: ScanRunRecord | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": row.id,
        "user_id": row.user_id,
        "repo_url": row.repo_url,
        "branch": row.branch,
        "installation_id": row.installation_id,
        "enabled": row.enabled,
        "scan_interval_minutes": row.scan_interval_minutes,
        "scanners": _json_load(row.scanners_json, ["vuln", "misconfig", "secret"]),
        "last_commit_sha": row.last_commit_sha,
        "last_db_updated_at": row.last_db_updated_at,
        "last_status": row.last_status,
        "last_error": row.last_error,
        "last_scanned_at": _iso(row.last_scanned_at),
        "next_scan_at": _iso(row.next_scan_at),
        "created_at": _iso(row.created_at),
        "updated_at": _iso(row.updated_at),
    }
    if latest_scan is not None:
        payload["latest_scan"] = serialize_scan_summary(latest_scan)
    else:
        payload["latest_scan"] = None
    return payload


def serialize_scan_summary(row: ScanRunRecord) -> dict[str, Any]:
    return {
        "id": row.id,
        "repo_id": row.repo_id,
        "trigger_type": row.trigger_type,
        "status": row.status,
        "commit_sha": row.commit_sha,
        "trivy_db_updated_at": row.trivy_db_updated_at,
        "findings_count": row.findings_count,
        "new_findings_count": row.new_findings_count,
        "fixed_findings_count": row.fixed_findings_count,
        "counts": _json_load(row.counts_json, {}),
        "has_report": bool(row.report_markdown),
        "error_message": row.error_message,
        "created_at": _iso(row.created_at),
        "started_at": _iso(row.started_at),
        "finished_at": _iso(row.finished_at),
    }


def serialize_scan_detail(row: ScanRunRecord) -> dict[str, Any]:
    summary = serialize_scan_summary(row)
    summary.update(
        {
            "findings": _json_load(row.findings_json, []),
            "new_findings": _json_load(row.new_findings_json, []),
            "fixed_findings": _json_load(row.fixed_findings_json, []),
            "report_markdown": row.report_markdown,
            "solutions": _json_load(row.solutions_json, []),
        }
    )
    return summary


class NullScanRepository:
    """No-op scan repository returned when PostgreSQL is disabled."""

    @property
    def enabled(self) -> bool:
        return False


class ScanRepository:
    """Async SQLAlchemy repository for monitored repos, GitHub App installations, and scan runs."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    @property
    def enabled(self) -> bool:
        return True

    async def upsert_installation(
        self,
        *,
        user_id: str,
        installation_id: int,
        account_login: str,
        account_type: str = "User",
    ) -> dict[str, Any]:
        now = utcnow()
        async with self._session_factory() as session:
            existing = (
                await session.execute(
                    select(GitHubInstallationRecord).where(
                        GitHubInstallationRecord.user_id == user_id,
                        GitHubInstallationRecord.installation_id == installation_id,
                    )
                )
            ).scalar_one_or_none()
            if existing is None:
                record = GitHubInstallationRecord(
                    user_id=user_id,
                    installation_id=installation_id,
                    account_login=account_login,
                    account_type=account_type,
                    created_at=now,
                    updated_at=now,
                )
                session.add(record)
            else:
                existing.account_login = account_login
                existing.account_type = account_type
                existing.updated_at = now
                record = existing
            await session.commit()
            await session.refresh(record)
            return serialize_installation(record)

    async def list_installations(self, user_id: str) -> list[dict[str, Any]]:
        async with self._session_factory() as session:
            res = await session.execute(
                select(GitHubInstallationRecord)
                .where(GitHubInstallationRecord.user_id == user_id)
                .order_by(desc(GitHubInstallationRecord.updated_at))
            )
            return [serialize_installation(row) for row in res.scalars().all()]

    async def get_installation(self, user_id: str, installation_id: int) -> dict[str, Any] | None:
        async with self._session_factory() as session:
            row = (
                await session.execute(
                    select(GitHubInstallationRecord).where(
                        GitHubInstallationRecord.user_id == user_id,
                        GitHubInstallationRecord.installation_id == installation_id,
                    )
                )
            ).scalar_one_or_none()
            return serialize_installation(row) if row is not None else None

    async def count_user_repos(self, user_id: str) -> int:
        async with self._session_factory() as session:
            res = await session.execute(
                select(MonitoredRepoRecord.id).where(MonitoredRepoRecord.user_id == user_id)
            )
            return len(res.scalars().all())

    async def create_monitored_repo(
        self,
        *,
        user_id: str,
        repo_url: str,
        branch: str,
        installation_id: int | None,
        enabled: bool,
        scan_interval_minutes: int,
        scanners: list[str],
    ) -> dict[str, Any]:
        now = utcnow()
        async with self._session_factory() as session:
            existing = (
                await session.execute(
                    select(MonitoredRepoRecord).where(
                        MonitoredRepoRecord.user_id == user_id,
                        MonitoredRepoRecord.repo_url == repo_url,
                        MonitoredRepoRecord.branch == branch,
                    )
                )
            ).scalar_one_or_none()
            if existing is not None:
                raise ValueError(f"Repository '{repo_url}' on branch '{branch}' is already registered.")

            record = MonitoredRepoRecord(
                user_id=user_id,
                repo_url=repo_url,
                branch=branch,
                installation_id=installation_id,
                enabled=enabled,
                scan_interval_minutes=scan_interval_minutes,
                scanners_json=json.dumps(scanners),
                last_status="pending" if enabled else "disabled",
                next_scan_at=now,
                created_at=now,
                updated_at=now,
            )
            session.add(record)
            await session.commit()
            await session.refresh(record)
            return serialize_repo(record)

    async def list_monitored_repos(self, user_id: str) -> list[dict[str, Any]]:
        async with self._session_factory() as session:
            repos_res = await session.execute(
                select(MonitoredRepoRecord)
                .where(MonitoredRepoRecord.user_id == user_id)
                .order_by(desc(MonitoredRepoRecord.created_at))
            )
            repos = list(repos_res.scalars().all())
            if not repos:
                return []

            repo_ids = [r.id for r in repos]
            scans_res = await session.execute(
                select(ScanRunRecord)
                .where(ScanRunRecord.repo_id.in_(repo_ids))
                .order_by(desc(ScanRunRecord.created_at))
            )
            latest_by_repo: dict[str, ScanRunRecord] = {}
            for scan in scans_res.scalars().all():
                if scan.repo_id not in latest_by_repo:
                    latest_by_repo[scan.repo_id] = scan

            return [serialize_repo(r, latest_scan=latest_by_repo.get(r.id)) for r in repos]

    async def get_monitored_repo(self, user_id: str, repo_id: str) -> dict[str, Any] | None:
        async with self._session_factory() as session:
            repo = (
                await session.execute(
                    select(MonitoredRepoRecord).where(
                        MonitoredRepoRecord.id == repo_id,
                        MonitoredRepoRecord.user_id == user_id,
                    )
                )
            ).scalar_one_or_none()
            if repo is None:
                return None
            latest = (
                await session.execute(
                    select(ScanRunRecord)
                    .where(ScanRunRecord.repo_id == repo.id)
                    .order_by(desc(ScanRunRecord.created_at))
                    .limit(1)
                )
            ).scalar_one_or_none()
            return serialize_repo(repo, latest_scan=latest)

    async def update_monitored_repo(
        self,
        user_id: str,
        repo_id: str,
        *,
        enabled: bool | None = None,
        branch: str | None = None,
        scan_interval_minutes: int | None = None,
        installation_id: int | None = None,
        scanners: list[str] | None = None,
    ) -> dict[str, Any] | None:
        now = utcnow()
        async with self._session_factory() as session:
            repo = (
                await session.execute(
                    select(MonitoredRepoRecord).where(
                        MonitoredRepoRecord.id == repo_id,
                        MonitoredRepoRecord.user_id == user_id,
                    )
                )
            ).scalar_one_or_none()
            if repo is None:
                return None

            if enabled is not None:
                was_enabled = repo.enabled
                repo.enabled = enabled
                if enabled and not was_enabled:
                    repo.next_scan_at = now
                    if repo.last_status == "disabled":
                        repo.last_status = "pending"
                elif not enabled and repo.last_status == "pending":
                    repo.last_status = "disabled"
            if branch is not None:
                repo.branch = branch
                repo.last_commit_sha = None
                repo.last_etag = None
            if scan_interval_minutes is not None:
                repo.scan_interval_minutes = scan_interval_minutes
                if repo.last_scanned_at is not None:
                    last = repo.last_scanned_at
                    last_aware = last if last.tzinfo else last.replace(tzinfo=UTC)
                    repo.next_scan_at = max(now, last_aware + timedelta(minutes=scan_interval_minutes))
            if installation_id is not None:
                repo.installation_id = installation_id
            if scanners is not None:
                repo.scanners_json = json.dumps(scanners)

            repo.updated_at = now
            await session.commit()
            await session.refresh(repo)
            return serialize_repo(repo)

    async def delete_monitored_repo(self, user_id: str, repo_id: str) -> bool:
        async with self._session_factory() as session:
            res = await session.execute(
                delete(MonitoredRepoRecord).where(
                    MonitoredRepoRecord.id == repo_id,
                    MonitoredRepoRecord.user_id == user_id,
                )
            )
            await session.commit()
            return bool(res.rowcount and res.rowcount > 0)

    async def enqueue_scan_run(
        self,
        *,
        repo_id: str,
        user_id: str,
        trigger_type: str = "manual",
    ) -> dict[str, Any]:
        now = utcnow()
        async with self._session_factory() as session:
            scan = ScanRunRecord(
                repo_id=repo_id,
                user_id=user_id,
                trigger_type=trigger_type,
                status="queued",
                created_at=now,
            )
            session.add(scan)
            await session.commit()
            await session.refresh(scan)
            return serialize_scan_summary(scan)

    async def claim_queued_scan_runs(self, *, limit: int = 5) -> list[dict[str, Any]]:
        """Atomically claim queued manual scan runs for execution."""
        now = utcnow()
        async with self._session_factory() as session:
            stmt = (
                select(ScanRunRecord, MonitoredRepoRecord)
                .join(MonitoredRepoRecord, ScanRunRecord.repo_id == MonitoredRepoRecord.id)
                .where(ScanRunRecord.status == "queued")
                .order_by(ScanRunRecord.created_at.asc())
                .limit(limit)
            )
            if session.bind and session.bind.dialect.name == "postgresql":
                stmt = stmt.with_for_update(skip_locked=True)

            rows = (await session.execute(stmt)).all()
            claimed: list[dict[str, Any]] = []
            for scan, repo in rows:
                scan.status = "running"
                scan.started_at = now
                repo.last_status = "running"
                claimed.append({"scan": serialize_scan_summary(scan), "repo": serialize_repo(repo)})
            if claimed:
                await session.commit()
            return claimed

    async def claim_due_repos(self, *, limit: int = 5) -> list[dict[str, Any]]:
        """Atomically claim enabled repositories whose `next_scan_at` is due."""
        now = utcnow()
        async with self._session_factory() as session:
            stmt = (
                select(MonitoredRepoRecord)
                .where(
                    MonitoredRepoRecord.enabled.is_(True),
                    MonitoredRepoRecord.next_scan_at <= now,
                    MonitoredRepoRecord.last_status != "running",
                )
                .order_by(MonitoredRepoRecord.next_scan_at.asc())
                .limit(limit)
            )
            if session.bind and session.bind.dialect.name == "postgresql":
                stmt = stmt.with_for_update(skip_locked=True)

            repos = list((await session.execute(stmt)).scalars().all())
            claimed: list[dict[str, Any]] = []
            for repo in repos:
                repo.last_status = "running"
                # Lease window prevents duplicate pickup if a worker crashes mid-scan
                repo.next_scan_at = now + timedelta(minutes=15)
                scan = ScanRunRecord(
                    repo_id=repo.id,
                    user_id=repo.user_id,
                    trigger_type="scheduled",
                    status="running",
                    created_at=now,
                    started_at=now,
                )
                session.add(scan)
                await session.flush()
                claimed.append({"scan": serialize_scan_summary(scan), "repo": serialize_repo(repo)})
            if claimed:
                await session.commit()
            return claimed

    async def get_latest_completed_findings(self, repo_id: str) -> list[dict[str, Any]]:
        async with self._session_factory() as session:
            row = (
                await session.execute(
                    select(ScanRunRecord)
                    .where(
                        ScanRunRecord.repo_id == repo_id,
                        ScanRunRecord.status == "completed",
                    )
                    .order_by(desc(ScanRunRecord.finished_at), desc(ScanRunRecord.created_at))
                    .limit(1)
                )
            ).scalar_one_or_none()
            return _json_load(row.findings_json, []) if row is not None else []

    async def complete_scan_run(
        self,
        *,
        scan_id: str,
        repo_id: str,
        status: str,
        commit_sha: str | None,
        etag: str | None,
        trivy_db_updated_at: str | None,
        counts: dict[str, Any],
        findings: list[dict[str, Any]],
        new_findings: list[dict[str, Any]],
        fixed_findings: list[dict[str, Any]],
        report_markdown: str,
        solutions: list[dict[str, Any]],
        error_message: str | None = None,
    ) -> None:
        now = utcnow()
        async with self._session_factory() as session:
            scan = await session.get(ScanRunRecord, scan_id)
            repo = await session.get(MonitoredRepoRecord, repo_id)

            if scan is not None:
                scan.status = status
                scan.commit_sha = commit_sha
                scan.trivy_db_updated_at = trivy_db_updated_at
                scan.findings_count = sum(
                    int(v) for v in (counts.get("severity") or {}).values()
                ) if counts else len(findings)
                scan.new_findings_count = len(new_findings)
                scan.fixed_findings_count = len(fixed_findings)
                scan.counts_json = json.dumps(counts)
                scan.findings_json = json.dumps(findings)
                scan.new_findings_json = json.dumps(new_findings)
                scan.fixed_findings_json = json.dumps(fixed_findings)
                scan.report_markdown = report_markdown
                scan.solutions_json = json.dumps(solutions)
                scan.error_message = error_message
                scan.finished_at = now

            if repo is not None:
                repo.last_status = status
                repo.last_error = error_message
                if commit_sha:
                    repo.last_commit_sha = commit_sha
                if etag:
                    repo.last_etag = etag
                if trivy_db_updated_at:
                    repo.last_db_updated_at = trivy_db_updated_at
                if status in {"completed", "skipped_unchanged"}:
                    repo.last_scanned_at = now
                repo.next_scan_at = now + timedelta(minutes=repo.scan_interval_minutes)
                repo.updated_at = now

            await session.commit()

    async def list_scan_runs(
        self,
        user_id: str,
        repo_id: str,
        *,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        async with self._session_factory() as session:
            res = await session.execute(
                select(ScanRunRecord)
                .where(
                    ScanRunRecord.user_id == user_id,
                    ScanRunRecord.repo_id == repo_id,
                )
                .order_by(desc(ScanRunRecord.created_at))
                .limit(limit)
            )
            return [serialize_scan_summary(row) for row in res.scalars().all()]

    async def get_scan_run(self, user_id: str, scan_id: str) -> dict[str, Any] | None:
        async with self._session_factory() as session:
            row = (
                await session.execute(
                    select(ScanRunRecord).where(
                        ScanRunRecord.id == scan_id,
                        ScanRunRecord.user_id == user_id,
                    )
                )
            ).scalar_one_or_none()
            return serialize_scan_detail(row) if row is not None else None

