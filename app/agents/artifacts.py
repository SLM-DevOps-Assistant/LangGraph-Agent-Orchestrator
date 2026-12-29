"""Shared helpers for extracting inline UI artifacts and GitHub URLs across agents."""

from __future__ import annotations

import json
import re
from pathlib import PurePosixPath
from typing import Any

_URL_PATTERN = re.compile(r"https://(?:github|gitlab)\.com/[^\s\"'<>)}\]]+")
_ARTIFACT_TAG_RE = re.compile(
    r"<document_artifact\b([^>]*)>(.*?)</document_artifact>",
    re.DOTALL | re.IGNORECASE,
)
_ATTR_RE = re.compile(r'([a-zA-Z_][\w\-]*)\s*=\s*"([^"]*)"')

_EXT_TO_LANGUAGE: dict[str, str] = {
    ".md": "markdown",
    ".mdx": "markdown",
    ".rst": "rst",
    ".py": "python",
    ".pyi": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".kt": "kotlin",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".h": "cpp",
    ".c": "c",
    ".cs": "csharp",
    ".rb": "ruby",
    ".php": "php",
    ".sh": "bash",
    ".bash": "bash",
    ".yml": "yaml",
    ".yaml": "yaml",
    ".json": "json",
    ".toml": "toml",
    ".ini": "ini",
    ".sql": "sql",
    ".html": "html",
    ".css": "css",
    ".dockerfile": "dockerfile",
}


def infer_language_from_filename(filename: str) -> str:
    """Infer a syntax-highlighting language label from a repository file path."""
    cleaned = filename.strip()
    lower_name = PurePosixPath(cleaned).name.lower()
    if (
        lower_name == "dockerfile"
        or lower_name.startswith("dockerfile.")
        or lower_name == ".dockerignore"
    ):
        return "dockerfile"
    if lower_name == "makefile":
        return "makefile"
    if lower_name.startswith("nginx") and lower_name.endswith(".conf"):
        return "nginx"
    if lower_name.startswith(".env."):
        return "dotenv"
    suffix = PurePosixPath(cleaned).suffix.lower()
    return _EXT_TO_LANGUAGE.get(suffix, "text")


def extract_inline_artifacts(
    raw_text: str,
    *,
    default_filename: str = "README.md",
    default_branch: str = "main",
) -> tuple[str, list[dict[str, Any]]]:
    """
    Extract `<document_artifact ...>...</document_artifact>` blocks from assistant text
    into structured UI artifact payloads and return `(cleaned_markdown, artifacts)`.
    """
    artifacts: list[dict[str, Any]] = []

    def _capture(match: re.Match[str]) -> str:
        attr_str, body = match.group(1), match.group(2).strip()
        if not body:
            return ""
        attrs = dict(_ATTR_RE.findall(attr_str))
        filename = attrs.get("filename", default_filename).strip() or default_filename
        owner = attrs.get("owner", "").strip() or None
        repo = attrs.get("repo", "").strip() or None
        branch = attrs.get("branch", default_branch).strip() or default_branch
        language = attrs.get("language", "").strip().lower() or infer_language_from_filename(
            filename
        )
        provider = attrs.get("provider", "").strip().lower() or "github"
        artifact_id = f"{owner}/{repo}/{filename}" if owner and repo else filename
        artifacts.append(
            {
                "id": artifact_id,
                "filename": filename,
                "content": body,
                "language": language,
                "owner": owner,
                "repo": repo,
                "branch": branch,
                "provider": provider,
                "committed": False,
            }
        )
        return ""

    cleaned = _ARTIFACT_TAG_RE.sub(_capture, raw_text).strip()
    if not cleaned and artifacts:
        names = ", ".join(f"`{art['filename']}`" for art in artifacts)
        cleaned = (
            f"I prepared {names} in the interactive preview below. "
            "Would you like me to commit these changes to GitHub and open a Pull Request?"
        )
    return cleaned, artifacts


def extract_github_url(text: str) -> str | None:
    """Extract a GitHub or GitLab commit/PR/MR URL from an MCP tool response."""
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            for key in ("html_url", "web_url", "url"):
                val = data.get(key)
                if isinstance(val, str) and (
                    val.startswith("https://github.com/") or val.startswith("https://gitlab.com/")
                ):
                    return val
            commit = data.get("commit")
            if isinstance(commit, dict) and isinstance(commit.get("html_url"), str):
                return commit["html_url"]
    except Exception:
        pass
    match = _URL_PATTERN.search(text)
    return match.group(0) if match else None
