"""Pydantic schemas for Claude-style Project workspaces and knowledge files."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ProjectFileOut(BaseModel):
    """Serialized knowledge file attached to a project."""

    id: str
    filename: str
    content: str
    createdAt: int


class ProjectOut(BaseModel):
    """Serialized project workspace returned to the frontend."""

    id: str
    name: str
    description: str = ""
    customInstructions: str = ""
    repoUrl: str | None = None
    defaultBranch: str | None = None
    files: list[ProjectFileOut] = Field(default_factory=list)
    createdAt: int
    updatedAt: int


class ProjectCreateRequest(BaseModel):
    """Payload for creating a new project workspace."""

    id: str | None = Field(default=None, min_length=1, max_length=128)
    name: str = Field(..., min_length=1, max_length=160)
    description: str = Field(default="", max_length=1000)
    custom_instructions: str = Field(default="", max_length=8000)
    repo_url: str | None = Field(default=None, max_length=512)
    default_branch: str | None = Field(default=None, max_length=128)


class ProjectUpdateRequest(BaseModel):
    """Payload for partially updating a project workspace."""

    name: str | None = Field(default=None, min_length=1, max_length=160)
    description: str | None = Field(default=None, max_length=1000)
    custom_instructions: str | None = Field(default=None, max_length=8000)
    repo_url: str | None = Field(default=None, max_length=512)
    default_branch: str | None = Field(default=None, max_length=128)


class ProjectFileCreateRequest(BaseModel):
    """Payload for adding a knowledge file or snippet to a project."""

    id: str | None = Field(default=None, min_length=1, max_length=128)
    filename: str = Field(..., min_length=1, max_length=256)
    content: str = Field(..., min_length=1, max_length=60000)
