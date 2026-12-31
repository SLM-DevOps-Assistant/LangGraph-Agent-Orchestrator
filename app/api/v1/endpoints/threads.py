"""Per-user thread history and LLMOps audit endpoints backed by PostgreSQL."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request, status

from app.core.session import resolve_user_id

router = APIRouter(prefix="/api/v1", tags=["Threads & Audit"])


@router.get("/threads", summary="List authenticated user's saved conversation threads")
async def list_threads(
    request: Request,
    user_id: str | None = Query(default=None, min_length=1, max_length=128),
    project_id: str | None = Query(default=None, min_length=1, max_length=128),
    limit: int = Query(default=50, ge=1, le=200),
) -> dict[str, object]:
    """Return cross-device threads and messages owned by the verified user."""
    effective_user = await resolve_user_id(request, explicit_user_id=user_id, require_when_open=True)
    db = request.app.state.database
    threads = (
        await db.list_threads(effective_user, limit=limit, project_id=project_id)
        if db.enabled
        else []
    )
    return {"enabled": db.enabled, "threads": threads}


@router.get("/threads/{thread_id}", summary="Get a single conversation thread owned by the user")
async def get_thread(
    thread_id: str,
    request: Request,
    user_id: str | None = Query(default=None, min_length=1, max_length=128),
) -> dict[str, object]:
    """Return one thread and its messages, or 404 if not owned by the user."""
    effective_user = await resolve_user_id(request, explicit_user_id=user_id, require_when_open=True)
    db = request.app.state.database
    if not db.enabled:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Relational thread persistence is not enabled.",
        )
    thread = await db.get_thread(effective_user, thread_id)
    if thread is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Thread not found.")
    return {"thread": thread}


@router.delete("/threads/{thread_id}", summary="Delete a conversation thread owned by the user")
async def delete_thread(
    thread_id: str,
    request: Request,
    user_id: str | None = Query(default=None, min_length=1, max_length=128),
) -> dict[str, object]:
    """Delete a thread and its messages owned by the verified user."""
    effective_user = await resolve_user_id(request, explicit_user_id=user_id, require_when_open=True)
    db = request.app.state.database
    deleted = await db.delete_thread(effective_user, thread_id) if db.enabled else False
    return {"deleted": deleted, "thread_id": thread_id}


@router.get("/audit", summary="List recent user activity and LLMOps audit events")
async def list_audit_events(
    request: Request,
    user_id: str | None = Query(default=None, min_length=1, max_length=128),
    limit: int = Query(default=50, ge=1, le=200),
) -> dict[str, object]:
    """Return recent auth, chat, and repository commit audit logs for the user."""
    effective_user = await resolve_user_id(request, explicit_user_id=user_id, require_when_open=True)
    db = request.app.state.database
    events = await db.list_audit_logs(effective_user, limit=limit) if db.enabled else []
    return {"enabled": db.enabled, "events": events}

