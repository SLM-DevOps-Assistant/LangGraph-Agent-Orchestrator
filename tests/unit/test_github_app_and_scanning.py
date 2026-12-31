"""Unit and integration tests for GitHub App auth, repo scan API, worker, and reporting."""

from __future__ import annotations

import base64
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.config import Settings
from app.infrastructure.database import PostgresDatabase
from app.infrastructure.github_app import GitHubAppClient, build_app_jwt
from app.infrastructure.token_store import InMemoryTokenStore
from app.main import create_app
from app.services.scan_orchestrator import ScanOrchestrator, parse_github_repo_url
from app.services.security_reporter import diff_findings, generate_report_and_solutions
from app.workers.scanner_worker import run_worker_tick
from tests.conftest import FakeLLMClient


def _generate_test_rsa_pem() -> str:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    return pem.decode("utf-8")


def test_parse_github_repo_url_valid_and_ssrf_blocked() -> None:
    norm, owner, repo = parse_github_repo_url(
        "https://github.com/zerotrust-mlops/mlops_infrastructure.git"
    )
    assert norm == "https://github.com/zerotrust-mlops/mlops_infrastructure"
    assert owner == "zerotrust-mlops"
    assert repo == "mlops_infrastructure"

    for bad in (
        "http://github.com/zerotrust-mlops/mlops_infrastructure",
        "https://127.0.0.1/zerotrust-mlops/mlops_infrastructure",
        "https://gitlab.com/zerotrust-mlops/mlops_infrastructure",
        "https://github.com/zerotrust-mlops/mlops_infrastructure?token=1",
    ):
        with pytest.raises(ValueError):
            parse_github_repo_url(bad)


def test_github_app_jwt_signing_and_install_url() -> None:
    pem = _generate_test_rsa_pem()
    token = build_app_jwt("123456", pem.replace("\n", "\\n"))
    parts = token.split(".")
    assert len(parts) == 3

    padded_payload = parts[1] + "=" * (-len(parts[1]) % 4)
    claims = json.loads(base64.urlsafe_b64decode(padded_payload).decode("utf-8"))
    assert claims["iss"] == "123456"
    assert claims["exp"] > claims["iat"]

    client = GitHubAppClient(
        Settings(
            github_app_id="123456",
            github_app_slug="slm-devops-scanner",
            github_app_private_key=pem,
        )
    )
    url = client.build_install_url(state="nonce123")
    assert url == "https://github.com/apps/slm-devops-scanner/installations/new?state=nonce123"


@pytest.mark.asyncio
async def test_github_app_mint_token_and_etag_precheck() -> None:
    pem = _generate_test_rsa_pem()
    client = GitHubAppClient(
        Settings(
            github_app_id="99",
            github_app_slug="slm-scanner",
            github_app_private_key=pem,
        )
    )

    mint_resp = MagicMock()
    mint_resp.raise_for_status = MagicMock()
    mint_resp.json.return_value = {"token": "ghs_short_lived", "expires_at": "2026-12-31T02:00:00Z"}

    head_304 = MagicMock()
    head_304.status_code = 304
    head_304.headers = {}

    mock_http = AsyncMock()
    mock_http.post.return_value = mint_resp
    mock_http.get.return_value = head_304
    mock_http.__aenter__.return_value = mock_http

    with patch("app.infrastructure.github_app.httpx.AsyncClient", return_value=mock_http):
        token, expires_at = await client.mint_repo_read_token(42, repo_name="mlops_infrastructure")
        assert token == "ghs_short_lived"
        assert expires_at == "2026-12-31T02:00:00Z"

        head = await client.check_branch_head(
            "zerotrust-mlops",
            "mlops_infrastructure",
            "main",
            token=token,
            etag='"abc"',
            last_commit_sha="deadbeef",
        )
        assert head.changed is False
        assert head.commit_sha == "deadbeef"


@pytest.mark.asyncio
async def test_diff_findings_and_slm_report_generation(test_settings: Settings) -> None:
    prev = [
        {"fingerprint": "fp-old-fixed", "severity": "HIGH", "category": "vuln", "rule_id": "CVE-1"},
        {"fingerprint": "fp-persisted", "severity": "MEDIUM", "category": "misconfig", "rule_id": "DS002"},
    ]
    curr = [
        {
            "fingerprint": "fp-persisted",
            "severity": "MEDIUM",
            "category": "misconfig",
            "rule_id": "DS002",
            "target": "Dockerfile",
            "title": "Run as non-root",
            "resolution": "Add USER 10001",
        },
        {
            "fingerprint": "fp-new-crit",
            "severity": "CRITICAL",
            "category": "vuln",
            "rule_id": "CVE-2025-1111",
            "target": "requirements.txt",
            "package": "fastapi",
            "installed_version": "0.100.0",
            "fixed_version": "0.115.0",
            "title": "Critical issue",
        },
    ]

    new_f, fixed_f = diff_findings(curr, prev)
    assert [f["fingerprint"] for f in new_f] == ["fp-new-crit"]
    assert [f["fingerprint"] for f in fixed_f] == ["fp-old-fixed"]

    slm_json = json.dumps(
        {
            "executive_summary": "1 new critical CVE in fastapi requires immediate upgrade.",
            "solutions": [
                {
                    "title": "Upgrade fastapi to 0.115.0",
                    "severity": "CRITICAL",
                    "category": "vuln",
                    "target": "requirements.txt",
                    "recommended_solution": "Bump fastapi in requirements.txt.",
                    "patch_or_command": "fastapi>=0.115.0",
                }
            ],
        }
    )
    fake_llm = FakeLLMClient([AIMessage(content=slm_json)])
    report, solutions = await generate_report_and_solutions(
        fake_llm,
        test_settings,
        repo_url="https://github.com/zerotrust-mlops/mlops_infrastructure",
        branch="main",
        commit_sha="abc123",
        counts={"severity": {"CRITICAL": 1, "MEDIUM": 1}, "category": {"vuln": 1, "misconfig": 1}},
        findings=curr,
        new_findings=new_f,
        fixed_findings=fixed_f,
    )
    assert "AI Security Assessment" in report
    assert "Newly Detected Issues" in report
    assert solutions[0]["patch_or_command"] == "fastapi>=0.115.0"


class FakeSandboxScanMCP:
    """Fake MCP client simulating Sandbox `run_trivy_scan` and DB metadata checks."""

    def __init__(self, *, db_updated_at: str = "2026-12-31T00:00:00Z") -> None:
        self.db_updated_at = db_updated_at
        self.scan_calls: list[dict] = []

    async def execute_sandbox_json(
        self,
        tool_name: str,
        arguments: dict,
        *,
        auth_token: str | None = None,
    ) -> dict:
        self.scan_calls.append({"tool_name": tool_name, "arguments": arguments, "auth_token": auth_token})
        return {
            "status": "completed",
            "commit_sha": "sha-mlops-1",
            "trivy_db_updated_at": self.db_updated_at,
            "severity_counts": {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 1, "LOW": 0, "UNKNOWN": 0},
            "category_counts": {"vuln": 0, "misconfig": 2, "secret": 0},
            "findings": [
                {
                    "fingerprint": "fp-tf-1",
                    "category": "misconfig",
                    "severity": "HIGH",
                    "rule_id": "AVD-AWS-0086",
                    "title": "S3 bucket public access block missing",
                    "target": "terraform/s3.tf",
                    "resolution": "Enable block_public_acls = true",
                },
                {
                    "fingerprint": "fp-tf-2",
                    "category": "misconfig",
                    "severity": "MEDIUM",
                    "rule_id": "AVD-KSV-0001",
                    "title": "Container privilege escalation allowed",
                    "target": "k8s/deployment.yaml",
                    "resolution": "Set allowPrivilegeEscalation: false",
                },
            ],
        }

    async def get_trivy_db_status(self) -> dict:
        return {"db_present": True, "updated_at": self.db_updated_at}

    async def execute_tool(self, *args, **kwargs) -> str:
        return "{}"

    async def list_tools(self, *, auth_token: str | None = None) -> list[dict]:
        return []


@pytest.mark.asyncio
async def test_repos_api_and_worker_lifecycle(tmp_path) -> None:
    db = PostgresDatabase(f"sqlite+aiosqlite:///{tmp_path / 'scans.db'}")
    await db.init_schema()

    settings = Settings(
        checkpointer_backend="memory",
        auth_mode="none",
        scanner_min_interval_minutes=360,
        scanner_default_interval_minutes=360,
    )
    fake_mcp = FakeSandboxScanMCP()
    fake_llm = FakeLLMClient(
        [
            AIMessage(
                content=json.dumps(
                    {
                        "executive_summary": "Found 1 HIGH and 1 MEDIUM IaC misconfiguration.",
                        "solutions": [
                            {
                                "title": "Lock down S3 public access",
                                "severity": "HIGH",
                                "category": "misconfig",
                                "target": "terraform/s3.tf",
                                "recommended_solution": "Add aws_s3_bucket_public_access_block.",
                                "patch_or_command": "block_public_acls = true",
                            }
                        ],
                    }
                )
            )
        ]
    )

    app = create_app(
        settings=settings,
        llm_client=fake_llm,
        mcp_client=fake_mcp,
        token_store=InMemoryTokenStore(),
        database=db,
    )

    try:
        with TestClient(app) as client:
            # 1. Interval below 6 hours (360 min) must be rejected
            bad_resp = client.post(
                "/api/v1/repos?user_id=user-1",
                json={
                    "repo_url": "https://github.com/zerotrust-mlops/mlops_infrastructure",
                    "scan_interval_minutes": 10,
                },
            )
            assert bad_resp.status_code == 422

            # 2. Register repo with 6-hour schedule
            create_resp = client.post(
                "/api/v1/repos?user_id=user-1",
                json={
                    "repo_url": "https://github.com/zerotrust-mlops/mlops_infrastructure",
                    "branch": "main",
                    "enabled": True,
                    "scan_interval_minutes": 360,
                    "scan_immediately": False,
                },
            )
            assert create_resp.status_code == 201
            repo_id = create_resp.json()["repository"]["id"]

            # 3. Toggle enabled=False then enabled=True
            off_resp = client.patch(
                f"/api/v1/repos/{repo_id}?user_id=user-1",
                json={"enabled": False},
            )
            assert off_resp.status_code == 200
            assert off_resp.json()["repository"]["enabled"] is False

            on_resp = client.patch(
                f"/api/v1/repos/{repo_id}?user_id=user-1",
                json={"enabled": True},
            )
            assert on_resp.status_code == 200
            assert on_resp.json()["repository"]["enabled"] is True

            # 4. Trigger inline scan and verify report + proposed solutions
            scan_resp = client.post(f"/api/v1/repos/{repo_id}/scan?user_id=user-1&mode=inline")
            assert scan_resp.status_code == 202
            scan_data = scan_resp.json()["scan"]
            assert scan_data["status"] == "completed"
            assert scan_data["findings_count"] == 2
            assert scan_data["new_findings_count"] == 2
            assert "AI Security Assessment" in scan_data["report_markdown"]
            assert scan_data["solutions"][0]["patch_or_command"] == "block_public_acls = true"

            # 5. Another user cannot access user-1's repo or scan
            other_resp = client.get(f"/api/v1/scans/{scan_data['id']}?user_id=user-2")
            assert other_resp.status_code == 404

            # 6. Worker scheduled tick skips unchanged commit + unchanged Trivy DB
            # Force repo due now to test skip optimization
            from datetime import UTC, datetime, timedelta

            from sqlalchemy import update

            from app.infrastructure.scan_repository import MonitoredRepoRecord

            async with db._session_factory() as session:
                await session.execute(
                    update(MonitoredRepoRecord)
                    .where(MonitoredRepoRecord.id == repo_id)
                    .values(next_scan_at=datetime.now(UTC) - timedelta(minutes=1))
                )
                await session.commit()

            gh_app = GitHubAppClient(settings)
            orchestrator = ScanOrchestrator(
                settings=settings,
                database=db,
                mcp_client=fake_mcp,
                llm_client=fake_llm,
                github_app=gh_app,
            )
            with patch.object(
                gh_app,
                "check_branch_head",
                AsyncMock(
                    return_value=MagicMock(changed=False, commit_sha="sha-mlops-1", etag='"e1"')
                ),
            ):
                processed = await run_worker_tick(
                    orchestrator=orchestrator,
                    settings=settings,
                    database=db,
                )
            assert processed == 1
            # Only 1 actual sandbox Trivy call happened (the inline scan), NOT 2!
            assert len(fake_mcp.scan_calls) == 1

            scans_list = client.get(f"/api/v1/repos/{repo_id}/scans?user_id=user-1").json()["scans"]
            assert scans_list[0]["status"] == "skipped_unchanged"
    finally:
        await db.close()
