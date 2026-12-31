"""Tests for Claude-style Project workspaces: DB persistence, CRUD API, and context injection."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage

from app.agents.project_context import (
    MAX_FILE_CHARS,
    append_project_context,
    extract_project_repo_url,
    format_project_context,
)
from app.agents.shared_tools import detect_vcs_provider
from app.config import Settings
from app.infrastructure.database import PostgresDatabase
from app.infrastructure.token_store import InMemoryTokenStore
from app.main import create_app
from tests.conftest import FakeLLMClient, FakeMCPClient


def test_format_project_context_and_truncation() -> None:
    meta = {
        "project_context": {
            "id": "proj-1",
            "name": "Payments Service",
            "description": "Core billing microservice",
            "repoUrl": "https://github.com/acme/payments",
            "defaultBranch": "main",
            "customInstructions": "Always use FastAPI async endpoints.",
            "files": [
                {"filename": "arch.md", "content": "A" * (MAX_FILE_CHARS + 500)},
            ],
        }
    }
    block = format_project_context(meta)
    assert "Payments Service" in block
    assert "https://github.com/acme/payments" in block
    assert "Always use FastAPI async endpoints." in block
    assert "arch.md" in block
    assert "... [truncated]" in block
    assert extract_project_repo_url(meta) == "https://github.com/acme/payments"

    no_files_block = format_project_context(meta, include_files=False)
    assert "Payments Service" in no_files_block
    assert "arch.md" not in no_files_block

    assert append_project_context("BASE", None) == "BASE"
    assert append_project_context("BASE", meta).startswith("BASE")


def test_detect_vcs_provider_uses_project_repo_fallback() -> None:
    msgs = [HumanMessage(content="Review the Dockerfile please")]
    assert detect_vcs_provider(msgs) == "github"
    assert (
        detect_vcs_provider(
            msgs,
            metadata={"project_context": {"repoUrl": "https://gitlab.com/acme/infra"}},
        )
        == "gitlab"
    )
    # Explicit message reference still overrides project default
    gh_msgs = [HumanMessage(content="Review https://github.com/acme/other")]
    assert (
        detect_vcs_provider(
            gh_msgs,
            metadata={"project_context": {"repoUrl": "https://gitlab.com/acme/infra"}},
        )
        == "github"
    )


@pytest.mark.asyncio
async def test_projects_crud_and_orchestrator_context_injection(tmp_path) -> None:
    db_file = tmp_path / "projects.db"
    db = PostgresDatabase(f"sqlite+aiosqlite:///{db_file}")
    await db.init_schema()

    llm = FakeLLMClient(
        [
            AIMessage(content='{"agent": "documentation_agent", "reason": "Explain setup."}'),
            AIMessage(content="Here is the architecture overview for Payments Service."),
        ]
    )
    settings = Settings(checkpointer_backend="memory", auth_mode="none")
    app = create_app(
        settings=settings,
        llm_client=llm,
        mcp_client=FakeMCPClient(),
        token_store=InMemoryTokenStore(),
        database=db,
    )

    try:
        with TestClient(app) as client:
            # 1. Create a project
            create_resp = client.post(
                "/api/v1/projects?user_id=dev-user",
                json={
                    "name": "Payments Service",
                    "description": "Billing API",
                    "custom_instructions": "Follow strict PCI-DSS logging rules.",
                    "repo_url": "https://github.com/acme/payments",
                    "default_branch": "develop",
                },
            )
            assert create_resp.status_code == 201
            proj = create_resp.json()["project"]
            proj_id = proj["id"]
            assert proj["name"] == "Payments Service"
            assert proj["repoUrl"] == "https://github.com/acme/payments"
            assert proj["defaultBranch"] == "develop"

            # 2. Attach a knowledge file
            file_resp = client.post(
                f"/api/v1/projects/{proj_id}/files?user_id=dev-user",
                json={
                    "filename": "runbook.md",
                    "content": "Always drain workers before deploying.",
                },
            )
            assert file_resp.status_code == 201
            file_id = file_resp.json()["file"]["id"]

            # 3. Update instructions
            patch_resp = client.patch(
                f"/api/v1/projects/{proj_id}?user_id=dev-user",
                json={"custom_instructions": "Follow strict PCI-DSS and SOC2 rules."},
            )
            assert patch_resp.status_code == 200
            assert patch_resp.json()["project"]["customInstructions"] == (
                "Follow strict PCI-DSS and SOC2 rules."
            )

            # 4. Run orchestrate inside the project and verify system prompt injection
            chat_resp = client.post(
                "/api/v1/orchestrate",
                json={
                    "thread_id": "thread-proj-1",
                    "user_id": "dev-user",
                    "project_id": proj_id,
                    "prompt": "Explain how this repo is deployed.",
                },
            )
            assert chat_resp.status_code == 200
            assert chat_resp.json()["selected_agent"] == "documentation_agent"

            # Specialist LLM call (2nd call after router) must include project context & file
            assert len(llm.calls) >= 2
            router_user = llm.calls[0]["messages"][-1]["content"]
            assert "https://github.com/acme/payments" in router_user

            specialist_system = llm.calls[1]["messages"][0]["content"]
            specialist_user = llm.calls[1]["messages"][-1]["content"]
            assert "Payments Service" in specialist_system
            assert "https://github.com/acme/payments" in specialist_system
            assert "Follow strict PCI-DSS and SOC2 rules." in specialist_system
            assert "runbook.md" in specialist_system
            assert "Always drain workers before deploying." in specialist_system
            assert "owner=acme" in specialist_user
            assert "repo=payments" in specialist_user
            assert "branch=develop" in specialist_user

            # 5. Verify thread is linked to project_id and filterable
            threads_resp = client.get(
                f"/api/v1/threads?user_id=dev-user&project_id={proj_id}"
            )
            assert threads_resp.status_code == 200
            threads = threads_resp.json()["threads"]
            assert len(threads) == 1
            assert threads[0]["id"] == "thread-proj-1"
            assert threads[0]["projectId"] == proj_id

            # 6. Delete file, then delete project (thread survives as standalone)
            del_file = client.delete(
                f"/api/v1/projects/{proj_id}/files/{file_id}?user_id=dev-user"
            )
            assert del_file.status_code == 200
            assert del_file.json()["deleted"] is True

            del_proj = client.delete(f"/api/v1/projects/{proj_id}?user_id=dev-user")
            assert del_proj.status_code == 200
            assert del_proj.json()["deleted"] is True

            all_threads = client.get("/api/v1/threads?user_id=dev-user").json()["threads"]
            assert len(all_threads) == 1
            assert "projectId" not in all_threads[0]
    finally:
        await db.close()
