"""Secure per-user GitHub OAuth token and CSRF state storage (Redis or in-memory)."""

from __future__ import annotations

import base64
import hashlib
import json
import secrets
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from typing import Protocol

from cryptography.fernet import Fernet, InvalidToken

from app.config import Settings
from app.core.logging import get_logger

logger = get_logger("infrastructure.token_store")

_OAUTH_STATE_TTL_SECONDS = 600  # 10 minutes for user to finish GitHub OAuth login


@dataclass(frozen=True)
class GitHubTokenRecord:
    """Authenticated user's GitHub OAuth token and basic profile metadata."""

    access_token: str
    login: str
    avatar_url: str | None = None
    scopes: str = ""


@dataclass(frozen=True)
class OAuthStateRecord:
    """Short-lived CSRF state record binding an OAuth callback back to a user session."""

    user_id: str
    redirect_to: str


class TokenStoreProtocol(Protocol):
    """Protocol for storing per-user OAuth tokens and one-time CSRF states."""

    async def save_token(self, user_id: str, record: GitHubTokenRecord) -> None: ...
    async def get_token(self, user_id: str) -> GitHubTokenRecord | None: ...
    async def delete_token(self, user_id: str) -> None: ...
    async def create_oauth_state(self, user_id: str, redirect_to: str) -> str: ...
    async def consume_oauth_state(self, state: str) -> OAuthStateRecord | None: ...


class _TokenCipher:
    """Optional Fernet symmetric encryption for tokens stored at rest."""

    def __init__(self, secret: str) -> None:
        cleaned = secret.strip()
        if not cleaned:
            self._fernet: Fernet | None = None
            return
        # Accept either a raw 32-byte urlsafe Fernet key or derive one deterministically via SHA-256
        try:
            self._fernet = Fernet(cleaned.encode("utf-8"))
        except Exception:
            derived = base64.urlsafe_b64encode(hashlib.sha256(cleaned.encode("utf-8")).digest())
            self._fernet = Fernet(derived)

    def encrypt(self, plaintext: str) -> str:
        if self._fernet is None:
            return plaintext
        return "enc:" + self._fernet.encrypt(plaintext.encode("utf-8")).decode("utf-8")

    def decrypt(self, stored: str) -> str | None:
        if not stored.startswith("enc:"):
            return stored
        if self._fernet is None:
            logger.error("Encrypted token encountered but TOKEN_ENCRYPTION_KEY is not set.")
            return None
        try:
            return self._fernet.decrypt(stored[4:].encode("utf-8")).decode("utf-8")
        except InvalidToken:
            logger.error("Failed to decrypt stored GitHub OAuth token (key mismatch).")
            return None


class InMemoryTokenStore:
    """Zero-dependency in-memory token store for local development and tests."""

    def __init__(self, *, ttl_seconds: int = 86400 * 7, encryption_key: str = "") -> None:
        self._ttl = ttl_seconds
        self._cipher = _TokenCipher(encryption_key)
        self._tokens: dict[str, tuple[str, float]] = {}
        self._states: dict[str, tuple[OAuthStateRecord, float]] = {}

    async def save_token(self, user_id: str, record: GitHubTokenRecord) -> None:
        encoded = self._cipher.encrypt(json.dumps(asdict(record)))
        self._tokens[user_id] = (encoded, time.time() + self._ttl)

    async def get_token(self, user_id: str) -> GitHubTokenRecord | None:
        entry = self._tokens.get(user_id)
        if entry is None:
            return None
        encoded, expires_at = entry
        if time.time() > expires_at:
            self._tokens.pop(user_id, None)
            return None
        raw = self._cipher.decrypt(encoded)
        if not raw:
            return None
        return GitHubTokenRecord(**json.loads(raw))

    async def delete_token(self, user_id: str) -> None:
        self._tokens.pop(user_id, None)

    async def create_oauth_state(self, user_id: str, redirect_to: str) -> str:
        nonce = secrets.token_urlsafe(32)
        self._states[nonce] = (
            OAuthStateRecord(user_id=user_id, redirect_to=redirect_to),
            time.time() + _OAUTH_STATE_TTL_SECONDS,
        )
        return nonce

    async def consume_oauth_state(self, state: str) -> OAuthStateRecord | None:
        entry = self._states.pop(state, None)
        if entry is None:
            return None
        record, expires_at = entry
        if time.time() > expires_at:
            return None
        return record


class RedisTokenStore:
    """Production Redis-backed token store with TTL expiration and optional Fernet encryption."""

    def __init__(
        self,
        redis_url: str,
        *,
        ttl_seconds: int = 86400 * 7,
        encryption_key: str = "",
    ) -> None:
        import redis.asyncio as aioredis

        self._client = aioredis.from_url(redis_url, decode_responses=True)
        self._ttl = ttl_seconds
        self._cipher = _TokenCipher(encryption_key)

    async def save_token(self, user_id: str, record: GitHubTokenRecord) -> None:
        encoded = self._cipher.encrypt(json.dumps(asdict(record)))
        await self._client.set(f"github_oauth:token:{user_id}", encoded, ex=self._ttl)

    async def get_token(self, user_id: str) -> GitHubTokenRecord | None:
        encoded = await self._client.get(f"github_oauth:token:{user_id}")
        if not encoded:
            return None
        raw = self._cipher.decrypt(encoded)
        if not raw:
            return None
        return GitHubTokenRecord(**json.loads(raw))

    async def delete_token(self, user_id: str) -> None:
        await self._client.delete(f"github_oauth:token:{user_id}")

    async def create_oauth_state(self, user_id: str, redirect_to: str) -> str:
        nonce = secrets.token_urlsafe(32)
        payload = json.dumps({"user_id": user_id, "redirect_to": redirect_to})
        await self._client.set(
            f"github_oauth:state:{nonce}",
            payload,
            ex=_OAUTH_STATE_TTL_SECONDS,
        )
        return nonce

    async def consume_oauth_state(self, state: str) -> OAuthStateRecord | None:
        key = f"github_oauth:state:{state}"
        raw = await self._client.getdel(key)
        if not raw:
            return None
        data = json.loads(raw)
        return OAuthStateRecord(user_id=data["user_id"], redirect_to=data["redirect_to"])

    async def close(self) -> None:
        await self._client.aclose()


@asynccontextmanager
async def create_token_store(settings: Settings) -> AsyncIterator[TokenStoreProtocol]:
    """Yield a Redis or in-memory OAuth token store matching the checkpointer backend."""
    if settings.checkpointer_backend == "redis":
        logger.info("Initializing Redis OAuth token store at %s", settings.redis_url)
        store = RedisTokenStore(
            settings.redis_url,
            ttl_seconds=settings.github_oauth_token_ttl_seconds,
            encryption_key=settings.token_encryption_key,
        )
        try:
            yield store
        finally:
            await store.close()
        return

    logger.info("Using in-memory OAuth token store")
    yield InMemoryTokenStore(
        ttl_seconds=settings.github_oauth_token_ttl_seconds,
        encryption_key=settings.token_encryption_key,
    )
