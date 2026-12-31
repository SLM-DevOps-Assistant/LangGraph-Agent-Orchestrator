"""CRUD endpoints for per-user Project workspaces and Project Knowledge files."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request, status

from app.core.session import resolve_user_id
from app.schemas.projects import (
    ProjectCreateRequest,
    ProjectFileCreateRequest,
    ProjectUpdateRequest,
)

router = APIRouter(prefix="/api/v1", tags=["Projects"])


@router.get("/projects", summary="List user's project workspaces")
async def list_projects(
    request: Request,
    user_id: str | None = Query(default=None, min_length=1, max_length=128),
    limit: int = Query(default=50, ge=1, le=200),
) -> dict[str, object]:
    effective_user = await resolve_user_id(request, explicit_user_id=user_id, require_when_open=True)
    db = request.app.state.database
    projects = await db.list_projects(effective_user, limit=limit) if db.enabled else []
    return {"enabled": db.enabled, "projects": projects}


@router.post(
    "/projects",
    status_code=status.HTTP_201_CREATED,
    summary="Create a new project workspace",
)
async def create_project(
    body: ProjectCreateRequest,
    request: Request,
    user_id: str | None = Query(default=None, min_length=1, max_length=128),
) -> dict[str, object]:
    effective_user = await resolve_user_id(request, explicit_user_id=user_id, require_when_open=True)
    db = request.app.state.database
    if not db.enabled:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Relational project persistence is not enabled.",
        )
    project = await db.create_project(
        user_id=effective_user,
        name=body.name,
        description=body.description,
        custom_instructions=body.custom_instructions,
        repo_url=body.repo_url,
        default_branch=body.default_branch,
        project_id=body.id,
    )
    return {"project": project}


@router.get("/projects/{project_id}", summary="Get a project workspace by ID")
async def get_project(
    project_id: str,
    request: Request,
    user_id: str | None = Query(default=None, min_length=1, max_length=128),
) -> dict[str, object]:
    effective_user = await resolve_user_id(request, explicit_user_id=user_id, require_when_open=True)
    db = request.app.state.database
    if not db.enabled:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Relational project persistence is not enabled.",
        )
    project = await db.get_project(effective_user, project_id)
    if project is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Project not found.")
    return {"project": project}


@router.patch("/projects/{project_id}", summary="Update a project workspace")
async def update_project(
    project_id: str,
    body: ProjectUpdateRequest,
    request: Request,
    user_id: str | None = Query(default=None, min_length=1, max_length=128),
) -> dict[str, object]:
    effective_user = await resolve_user_id(request, explicit_user_id=user_id, require_when_open=True)
    db = request.app.state.database
    if not db.enabled:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Relational project persistence is not enabled.",
        )
    fields = body.model_fields_set
    kwargs: dict[str, object] = {
        "user_id": effective_user,
        "project_id": project_id,
    }
    if "name" in fields:
        kwargs["name"] = body.name
    if "description" in fields:
        kwargs["description"] = body.description
    if "custom_instructions" in fields:
        kwargs["custom_instructions"] = body.custom_instructions
    if "repo_url" in fields:
        kwargs["repo_url"] = body.repo_url
    if "default_branch" in fields:
        kwargs["default_branch"] = body.default_branch

    project = await db.update_project(**kwargs)
    if project is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Project not found.")
    return {"project": project}


@router.delete("/projects/{project_id}", summary="Delete a project workspace")
async def delete_project(
    project_id: str,
    request: Request,
    user_id: str | None = Query(default=None, min_length=1, max_length=128),
) -> dict[str, object]:
    effective_user = await resolve_user_id(request, explicit_user_id=user_id, require_when_open=True)
    db = request.app.state.database
    deleted = await db.delete_project(effective_user, project_id) if db.enabled else False
    return {"deleted": deleted, "project_id": project_id}


@router.post(
    "/projects/{project_id}/files",
    status_code=status.HTTP_201_CREATED,
    summary="Attach a knowledge file or snippet to a project",
)
async def add_project_file(
    project_id: str,
    body: ProjectFileCreateRequest,
    request: Request,
    user_id: str | None = Query(default=None, min_length=1, max_length=128),
) -> dict[str, object]:
    effective_user = await resolve_user_id(request, explicit_user_id=user_id, require_when_open=True)
    db = request.app.state.database
    if not db.enabled:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Relational project persistence is not enabled.",
        )
    file_rec = await db.add_project_file(
        user_id=effective_user,
        project_id=project_id,
        filename=body.filename,
        content=body.content,
        file_id=body.id,
    )
    if file_rec is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Project not found.")
    return {"file": file_rec}


@router.delete(
    "/projects/{project_id}/files/{file_id}",
    summary="Remove a knowledge file from a project",
)
async def delete_project_file(
    project_id: str,
    file_id: str,
    request: Request,
    user_id: str | None = Query(default=None, min_length=1, max_length=128),
) -> dict[str, object]:
    effective_user = await resolve_user_id(request, explicit_user_id=user_id, require_when_open=True)
    db = request.app.state.database
    deleted = (
        await db.delete_project_file(effective_user, project_id, file_id) if db.enabled else False
    )
    return {"deleted": deleted, "file_id": file_id}
