"""End-to-end orchestration for a single repository Trivy security scan."""

from __future__ import annotations

import json
import re
from typing import Any

from app.config import Settings
from app.core.logging import get_logger
from app.infrastructure.database import DatabaseProtocol
from app.infrastructure.github_app import GitHubAppClient
from app.infrastructure.llm_client import LLMClientProtocol
from app.infrastructure.mcp_client import MCPClientProtocol
from app.services.security_reporter import diff_findings, generate_report_and_solutions

logger = get_logger("services.scan_orchestrator")

_GITHUB_URL_RE = re.compile(
    r"^https://(?:www\.)?github\.com/([A-Za-z0-9_.\-]+)/([A-Za-z0-9_.\-]+?)(?:\.git)?/?$"
)


def parse_github_repo_url(repo_url: str) -> tuple[str, str, str]:
    """
    Validate and normalize a GitHub HTTPS repository URL.

    Prevents SSRF by rejecting non-GitHub hosts, IP literals, ports, and query strings.
    Returns `(normalized_url, owner, repo)`.
    """
    cleaned = repo_url.strip()
    match = _GITHUB_URL_RE.match(cleaned)
    if not match:
        raise ValueError(
            "Invalid GitHub repository URL. Expected format: https://github.com/<owner>/<repo>"
        )
    owner, repo = match.group(1), match.group(2)
    return f"https://github.com/{owner}/{repo}", owner, repo


class ScanOrchestrator:
    """Coordinates token minting, skip-unchanged pre-checks, Sandbox Trivy scan, and reporting."""

    def __init__(
        self,
        *,
        settings: Settings,
        database: DatabaseProtocol,
        mcp_client: MCPClientProtocol,
        llm_client: LLMClientProtocol,
        github_app: GitHubAppClient,
    ) -> None:
        self._settings = settings
        self._db = database
        self._mcp = mcp_client
        self._llm = llm_client
        self._github_app = github_app

    async def _mint_installation_token(
        self,
        installation_id: int | None,
        repo_name: str,
    ) -> str | None:
        if installation_id is None or not self._github_app.configured:
            return None
        token, _ = await self._github_app.mint_repo_read_token(
            installation_id,
            repo_name=repo_name,
        )
        return token

    async def _execute_sandbox_trivy(
        self,
        *,
        repo_url: str,
        branch: str,
        scanners: list[str],
        auth_token: str | None,
    ) -> dict[str, Any]:
        if hasattr(self._mcp, "execute_sandbox_json"):
            return await self._mcp.execute_sandbox_json(
                "run_trivy_scan",
                {"repo_url": repo_url, "branch": branch, "scanners": scanners},
                auth_token=auth_token,
            )
        raw = await self._mcp.execute_tool(
            "run_trivy_scan",
            {"repo_url": repo_url, "branch": branch, "scanners": scanners},
            allowed_tools={"run_trivy_scan"},
            agent_name="scanner_worker",
            auth_token=auth_token,
            readonly=True,
        )
        return json.loads(raw)

    async def _get_trivy_db_updated_at(self) -> str | None:
        if hasattr(self._mcp, "get_trivy_db_status"):
            status = await self._mcp.get_trivy_db_status()
            return status.get("updated_at")
        return None

    async def run_claimed_scan(self, claimed: dict[str, Any]) -> dict[str, Any]:
        """Execute a claimed `ScanRun` + `MonitoredRepo` item and persist results."""
        scan = claimed["scan"]
        repo = claimed["repo"]
        scan_id = str(scan["id"])
        repo_id = str(repo["id"])
        user_id = str(repo["user_id"])
        repo_url = str(repo["repo_url"])
        branch = str(repo["branch"])
        trigger_type = str(scan.get("trigger_type") or "scheduled")
        installation_id = repo.get("installation_id")
        scanners = list(repo.get("scanners") or ["vuln", "misconfig", "secret"])

        try:
            normalized_url, owner, repo_name = parse_github_repo_url(repo_url)
            token = await self._mint_installation_token(installation_id, repo_name)

            # Cheap pre-check for scheduled runs: skip if neither commit nor Trivy DB changed
            if trigger_type == "scheduled" and repo.get("last_scanned_at"):
                head = await self._github_app.check_branch_head(
                    owner,
                    repo_name,
                    branch,
                    token=token,
                    last_commit_sha=repo.get("last_commit_sha"),
                )
                db_updated_at = await self._get_trivy_db_updated_at()
                db_unchanged = bool(
                    db_updated_at
                    and repo.get("last_db_updated_at")
                    and db_updated_at == repo.get("last_db_updated_at")
                )
                if not head.changed and db_unchanged:
                    await self._db.scans.complete_scan_run(
                        scan_id=scan_id,
                        repo_id=repo_id,
                        status="skipped_unchanged",
                        commit_sha=head.commit_sha or repo.get("last_commit_sha"),
                        etag=head.etag,
                        trivy_db_updated_at=db_updated_at,
                        counts={},
                        findings=[],
                        new_findings=[],
                        fixed_findings=[],
                        report_markdown="Skipped: repository HEAD and Trivy vulnerability DB are unchanged since the last scan.",
                        solutions=[],
                    )
                    logger.info("Skipped unchanged scheduled scan | repo=%s@%s", normalized_url, branch)
                    return {"scan_id": scan_id, "status": "skipped_unchanged"}

            scan_result = await self._execute_sandbox_trivy(
                repo_url=normalized_url,
                branch=branch,
                scanners=scanners,
                auth_token=token,
            )

            findings = list(scan_result.get("findings") or [])
            previous_findings = await self._db.scans.get_latest_completed_findings(repo_id)
            new_findings, fixed_findings = diff_findings(findings, previous_findings)
            counts = {
                "severity": scan_result.get("severity_counts") or {},
                "category": scan_result.get("category_counts") or {},
            }
            commit_sha = scan_result.get("commit_sha")
            db_updated_at = scan_result.get("trivy_db_updated_at")

            report_markdown, solutions = await generate_report_and_solutions(
                self._llm,
                self._settings,
                repo_url=normalized_url,
                branch=branch,
                commit_sha=commit_sha,
                counts=counts,
                findings=findings,
                new_findings=new_findings,
                fixed_findings=fixed_findings,
            )

            await self._db.scans.complete_scan_run(
                scan_id=scan_id,
                repo_id=repo_id,
                status="completed",
                commit_sha=commit_sha,
                etag=None,
                trivy_db_updated_at=db_updated_at,
                counts=counts,
                findings=findings,
                new_findings=new_findings,
                fixed_findings=fixed_findings,
                report_markdown=report_markdown,
                solutions=solutions,
            )
            await self._db.record_audit(
                user_id=user_id,
                event_type="security_scan",
                selected_agent="trivy_scanner",
                prompt_preview=f"{normalized_url}@{branch} ({trigger_type})",
                detail=json.dumps({"scan_id": scan_id, "counts": counts}),
            )
            logger.info(
                "Completed Trivy scan | repo=%s@%s | findings=%d | new=%d",
                normalized_url,
                branch,
                len(findings),
                len(new_findings),
            )
            return {
                "scan_id": scan_id,
                "status": "completed",
                "findings_count": len(findings),
                "new_findings_count": len(new_findings),
            }
        except Exception as exc:
            logger.error("Security scan failed | repo=%s | err=%s", repo_url, exc)
            await self._db.scans.complete_scan_run(
                scan_id=scan_id,
                repo_id=repo_id,
                status="failed",
                commit_sha=repo.get("last_commit_sha"),
                etag=None,
                trivy_db_updated_at=repo.get("last_db_updated_at"),
                counts={},
                findings=[],
                new_findings=[],
                fixed_findings=[],
                report_markdown="",
                solutions=[],
                error_message=str(exc)[:1000],
            )
            return {"scan_id": scan_id, "status": "failed", "error": str(exc)}

