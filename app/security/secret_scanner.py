"""Single-responsibility secret scanning, redaction, and logging filter (DLP)."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

_PLACEHOLDER_MARKERS = (
    "replace_with",
    "your_",
    "example",
    "changeme",
    "dummy",
    "placeholder",
    "<token>",
    "<secret>",
    "<password>",
    "slm_local_dev_password",
    "redacted_secret",
)


@dataclass(frozen=True)
class SecretFinding:
    """Metadata describing a matched secret without storing the secret value."""

    secret_type: str
    start: int
    end: int


@dataclass(frozen=True)
class RedactionResult:
    """Outcome of scrubbing text for sensitive credentials."""

    text: str
    findings: tuple[SecretFinding, ...]

    @property
    def has_secrets(self) -> bool:
        return bool(self.findings)

    @property
    def secret_types(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(f.secret_type for f in self.findings))


_SECRET_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "private_key_pem",
        re.compile(
            r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----[\s\S]*?(?:-----END (?:[A-Z0-9 ]+ )?PRIVATE KEY-----|$)"
        ),
    ),
    ("github_token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,})\b")),
    ("gitlab_token", re.compile(r"\bglpat-[A-Za-z0-9\-_]{20,}\b")),
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}\b")),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("api_key_sk", re.compile(r"\bsk-[A-Za-z0-9\-_]{20,}\b")),
    (
        "database_dsn_credentials",
        re.compile(r"\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|amqp)://[^:\s/@]+:([^@\s/]+)@[^\s\"'<>]+"),
    ),
    (
        "env_secret_assignment",
        re.compile(
            r"\b(?:AWS_SECRET_ACCESS_KEY|GITHUB_OAUTH_CLIENT_SECRET|GITLAB_OAUTH_CLIENT_SECRET|"
            r"DEEPSEEK_API_KEY|LLM_API_KEY|OPENAI_API_KEY|TOKEN_ENCRYPTION_KEY|SESSION_SECRET|"
            r"DATABASE_URL_PASSWORD|PRIVATE_KEY)\s*[:=]\s*[\"']?([A-Za-z0-9+/=_\-:.@]{16,})[\"']?"
        ),
    ),
)


_GENERIC_PLACEHOLDER_TYPES: frozenset[str] = frozenset(
    {"database_dsn_credentials", "env_secret_assignment"}
)


def _is_placeholder(secret_type: str, matched_text: str) -> bool:
    if secret_type not in _GENERIC_PLACEHOLDER_TYPES:
        return False
    lower = matched_text.lower()
    return any(marker in lower for marker in _PLACEHOLDER_MARKERS)


class SecretScanner:
    """Detect and mask credentials across inputs, tool outputs, responses, and commits."""

    def __init__(self, *, enabled: bool = True) -> None:
        self._enabled = enabled

    def scan(self, text: str) -> tuple[SecretFinding, ...]:
        """Return metadata for all real non-placeholder secrets detected in `text`."""
        if not self._enabled or not text:
            return ()

        findings: list[SecretFinding] = []
        for secret_type, pattern in _SECRET_RULES:
            for match in pattern.finditer(text):
                snippet = match.group(0)
                if _is_placeholder(secret_type, snippet):
                    continue
                findings.append(
                    SecretFinding(
                        secret_type=secret_type,
                        start=match.start(),
                        end=match.end(),
                    )
                )
        return tuple(findings)

    def find_secret_types(self, text: str) -> list[str]:
        """Return deduplicated secret category names present in `text`."""
        return list(dict.fromkeys(f.secret_type for f in self.scan(text)))

    def redact(self, text: str) -> RedactionResult:
        """Replace detected secrets with deterministic non-sensitive placeholders."""
        if not self._enabled or not text:
            return RedactionResult(text=text, findings=())

        collected: list[SecretFinding] = []
        redacted = text
        for secret_type, pattern in _SECRET_RULES:

            def _replace(match: re.Match[str], st: str = secret_type) -> str:
                snippet = match.group(0)
                if _is_placeholder(st, snippet):
                    return snippet
                collected.append(SecretFinding(secret_type=st, start=match.start(), end=match.end()))
                return f"[REDACTED_SECRET:{st}]"

            redacted = pattern.sub(_replace, redacted)

        return RedactionResult(text=redacted, findings=tuple(collected))


class SecretMaskingLogFilter(logging.Filter):
    """Logging filter preventing accidental secret leakage in stdout/container logs."""

    def __init__(self, scanner: SecretScanner | None = None) -> None:
        super().__init__()
        self._scanner = scanner or SecretScanner()

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
        except Exception:
            return True
        res = self._scanner.redact(rendered)
        if res.has_secrets:
            record.msg = res.text
            record.args = ()
        return True
