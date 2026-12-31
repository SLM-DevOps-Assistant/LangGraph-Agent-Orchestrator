"""GitHub App JWT signing, installation lookup, and short-lived read-only token minting."""

from __future__ import annotations

import base64
import json
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode

import httpx
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa

from app.config import Settings
from app.core.errors import UpstreamServiceError
from app.core.logging import get_logger

logger = get_logger("infrastructure.github_app")

GITHUB_API_BASE = "https://api.github.com"


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def normalize_pem_key(raw_key: str) -> str:
    """Normalize single-line env PEM strings containing escaped `\\n` into valid PEM text."""
    return raw_key.strip().replace("\\n", "\n")


def build_app_jwt(app_id: str, private_key_pem: str, *, ttl_seconds: int = 540) -> str:
    """Sign an RS256 GitHub App JWT valid for up to 10 minutes using `cryptography`."""
    cleaned_app_id = app_id.strip()
    normalized_pem = normalize_pem_key(private_key_pem)
    if not cleaned_app_id or not normalized_pem:
        raise ValueError("GitHub App ID and private key are required.")

    private_key = serialization.load_pem_private_key(
        normalized_pem.encode("utf-8"),
        password=None,
    )
    if not isinstance(private_key, rsa.RSAPrivateKey):
        raise ValueError("GitHub App private key must be an RSA private key.")

    now = int(time.time())
    header = {"alg": "RS256", "typ": "JWT"}
    payload = {
        "iat": now - 60,
        "exp": now + ttl_seconds,
        "iss": cleaned_app_id,
    }
    signing_input = (
        f"{_b64url(json.dumps(header, separators=(',', ':')).encode('utf-8'))}."
        f"{_b64url(json.dumps(payload, separators=(',', ':')).encode('utf-8'))}"
    )
    signature = private_key.sign(
        signing_input.encode("ascii"),
        padding.PKCS1v15(),
        hashes.SHA256(),
    )
    return f"{signing_input}.{_b64url(signature)}"


@dataclass(frozen=True)
class BranchHeadStatus:
    """Lightweight pre-check result for whether a branch's remote HEAD changed."""

    changed: bool
    commit_sha: str | None
    etag: str | None
    rate_limited: bool = False


class GitHubAppClient:
    """Client for minting short-lived, repo-scoped read-only GitHub App installation tokens."""

    def __init__(self, settings: Settings) -> None:
        self._app_id = settings.github_app_id.strip()
        self._app_slug = settings.github_app_slug.strip()
        self._private_key = settings.github_app_private_key.strip()

    @property
    def configured(self) -> bool:
        return bool(self._app_id and self._private_key)

    def build_install_url(self, *, state: str) -> str:
        """Build the GitHub App installation URL carrying an anti-CSRF state nonce."""
        if not self._app_slug:
            raise ValueError("GITHUB_APP_SLUG is not configured.")
        query = urlencode({"state": state})
        return f"https://github.com/apps/{self._app_slug}/installations/new?{query}"

    def _app_headers(self) -> dict[str, str]:
        token = build_app_jwt(self._app_id, self._private_key)
        return {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }

    async def get_installation(self, installation_id: int) -> dict[str, Any]:
        """Fetch installation metadata (account login, type, repository selection)."""
        url = f"{GITHUB_API_BASE}/app/installations/{installation_id}"
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.get(url, headers=self._app_headers())
                resp.raise_for_status()
                return dict(resp.json())
        except httpx.HTTPStatusError as exc:
            raise UpstreamServiceError(
                "GitHub App",
                f"Failed to fetch installation {installation_id}: HTTP {exc.response.status_code}",
            ) from exc
        except Exception as exc:
            raise UpstreamServiceError("GitHub App", str(exc)) from exc

    async def mint_repo_read_token(
        self,
        installation_id: int,
        *,
        repo_name: str | None = None,
    ) -> tuple[str, str]:
        """
        Mint a 1-hour installation token scoped to `contents: read` (and `repo_name` when provided).

        Returns `(access_token, expires_at)`.
        """
        url = f"{GITHUB_API_BASE}/app/installations/{installation_id}/access_tokens"
        body: dict[str, Any] = {"permissions": {"contents": "read"}}
        if repo_name:
            body["repositories"] = [repo_name]

        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.post(url, headers=self._app_headers(), json=body)
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPStatusError as exc:
            raise UpstreamServiceError(
                "GitHub App",
                f"Failed to mint installation token: HTTP {exc.response.status_code} {exc.response.text[:200]}",
            ) from exc
        except Exception as exc:
            raise UpstreamServiceError("GitHub App", str(exc)) from exc

        token = str(data.get("token") or "").strip()
        if not token:
            raise UpstreamServiceError("GitHub App", "GitHub returned an empty installation token.")
        return token, str(data.get("expires_at") or "")

    async def list_installation_repos(
        self,
        installation_id: int,
        *,
        per_page: int = 100,
    ) -> list[dict[str, Any]]:
        """List repositories accessible to a GitHub App installation."""
        token, _ = await self.mint_repo_read_token(installation_id)
        url = f"{GITHUB_API_BASE}/installation/repositories"
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.get(url, headers=headers, params={"per_page": per_page})
                resp.raise_for_status()
                data = resp.json()
                return list(data.get("repositories") or [])
        except Exception as exc:
            raise UpstreamServiceError("GitHub App", f"Failed to list installation repos: {exc}") from exc

    async def check_branch_head(
        self,
        owner: str,
        repo: str,
        branch: str,
        *,
        token: str | None = None,
        etag: str | None = None,
        last_commit_sha: str | None = None,
    ) -> BranchHeadStatus:
        """
        Perform a cheap ETag-conditional check for the latest commit on `branch`.

        A 304 Not Modified response does not consume GitHub API rate limit quota.
        """
        url = f"{GITHUB_API_BASE}/repos/{owner}/{repo}/commits/{branch}"
        headers = {
            "Accept": "application/vnd.github.sha",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"
        if etag:
            headers["If-None-Match"] = etag

        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(url, headers=headers)
        except Exception as exc:
            logger.warning("Branch head check failed for %s/%s@%s: %s", owner, repo, branch, exc)
            return BranchHeadStatus(changed=True, commit_sha=None, etag=etag)

        if resp.status_code == 304:
            return BranchHeadStatus(changed=False, commit_sha=last_commit_sha, etag=etag)

        if resp.status_code in {403, 429}:
            logger.warning("GitHub API rate-limited during pre-check for %s/%s", owner, repo)
            return BranchHeadStatus(changed=True, commit_sha=None, etag=etag, rate_limited=True)

        if resp.status_code >= 400:
            return BranchHeadStatus(changed=True, commit_sha=None, etag=etag)

        sha = resp.text.strip() or None
        new_etag = resp.headers.get("ETag") or etag
        changed = not (sha and last_commit_sha and sha == last_commit_sha)
        return BranchHeadStatus(changed=changed, commit_sha=sha, etag=new_etag)

