"""Root FastAPI router aggregator."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.v1.endpoints import (
    agents,
    auth,
    changes,
    docs,
    github_app,
    health,
    orchestrate,
    projects,
    repos,
    threads,
)

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(agents.router)
api_router.include_router(auth.session_router)
api_router.include_router(auth.router)
api_router.include_router(auth.gitlab_router)
api_router.include_router(github_app.router)
api_router.include_router(repos.router)
api_router.include_router(changes.router)
api_router.include_router(docs.router)
api_router.include_router(orchestrate.router)
api_router.include_router(projects.router)
api_router.include_router(threads.router)
