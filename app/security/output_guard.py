"""Single-responsibility output, generated-code, and commit safety validator."""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.security.secret_scanner import SecretScanner


@dataclass(frozen=True)
class SecurityWarning:
    """Structured security warning surfaced in API responses or commit checks."""

    code: str
    severity: str
    message: str
    location: str | None = None

    def to_dict(self) -> dict[str, str]:
        data: dict[str, str] = {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
        }
        if self.location:
            data["location"] = self.location
        return data


@dataclass(frozen=True)
class OutputScanResult:
    """Validated final response and any non-secret security advisories detected."""

    response: str
    warnings: tuple[SecurityWarning, ...]
    redacted_secrets: tuple[str, ...] = ()


_UNSAFE_CODE_RULES: tuple[tuple[str, str, str, re.Pattern[str]], ...] = (
    (
        "reverse_shell_pattern",
        "high",
        "Generated content contains a reverse-shell pattern (`/dev/tcp` or `nc -e`).",
        re.compile(r"(?:/dev/tcp/\d|bash\s+-i\s+>&|\bnc\b[^\n]{0,40}\s-e\s+/bin/(?:ba)?sh)", re.IGNORECASE),
    ),
    (
        "remote_pipe_exec",
        "high",
        "Unsafe pipe-to-shell command (`curl|wget ... | sh|bash`) detected.",
        re.compile(r"\b(?:curl|wget)\b[^\n|]{0,120}\|\s*(?:sh|bash|zsh|dash)\b", re.IGNORECASE),
    ),
    (
        "destructive_filesystem_rm",
        "high",
        "Destructive root-level `rm -rf /` command pattern detected.",
        re.compile(r"\brm\s+-[a-zA-Z]*[rf][a-zA-Z]*\s+/(?:\*|\s|$)"),
    ),
    (
        "privileged_container",
        "medium",
        "Container config enables `privileged: true`.",
        re.compile(r"\bprivileged\s*:\s*true\b", re.IGNORECASE),
    ),
    (
        "host_namespace_escape",
        "medium",
        "Kubernetes manifest enables host namespace sharing (`hostNetwork`/`hostPID`/`hostIPC`).",
        re.compile(r"\b(?:hostNetwork|hostPID|hostIPC)\s*:\s*true\b", re.IGNORECASE),
    ),
    (
        "world_writable_chmod",
        "medium",
        "Overly permissive `chmod 777` detected.",
        re.compile(r"\bchmod\s+(?:-R\s+)?777\b"),
    ),
)

_HIGH_RISK_COMMIT_CODES: frozenset[str] = frozenset(
    {"reverse_shell_pattern", "destructive_filesystem_rm"}
)


class OutputGuard:
    """Inspect model responses, generated artifacts, and commit payloads for secrets and unsafe patterns."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        secret_scanner: SecretScanner | None = None,
    ) -> None:
        self._enabled = enabled
        self._secret_scanner = secret_scanner or SecretScanner(enabled=enabled)

    def validate_response(
        self,
        response: str,
        *,
        artifacts: list[dict[str, str]] | None = None,
    ) -> OutputScanResult:
        """Scrub leaked secrets from chat outputs and flag unsafe command/infra patterns."""
        if not self._enabled:
            return OutputScanResult(response=response, warnings=())

        redacted = self._secret_scanner.redact(response)
        warnings: list[SecurityWarning] = []

        if redacted.has_secrets:
            warnings.append(
                SecurityWarning(
                    code="secret_redacted_in_output",
                    severity="high",
                    message=(
                        "Redacted sensitive credential(s) in response output: "
                        f"{', '.join(redacted.secret_types)}."
                    ),
                    location="response",
                )
            )

        self._collect_rule_warnings(redacted.text, location="response", out=warnings)

        for artifact in artifacts or []:
            filename = str(artifact.get("filename") or "artifact")
            content = str(artifact.get("content") or "")
            art_redacted = self._secret_scanner.redact(content)
            if art_redacted.has_secrets:
                artifact["content"] = art_redacted.text
                warnings.append(
                    SecurityWarning(
                        code="secret_redacted_in_artifact",
                        severity="high",
                        message=(
                            f"Redacted sensitive credential(s) in `{filename}`: "
                            f"{', '.join(art_redacted.secret_types)}."
                        ),
                        location=filename,
                    )
                )
            self._collect_rule_warnings(str(artifact.get("content") or ""), location=filename, out=warnings)

        deduped = tuple(
            {(w.code, w.location): w for w in warnings}.values()
        )
        return OutputScanResult(
            response=redacted.text,
            warnings=deduped,
            redacted_secrets=redacted.secret_types,
        )

    def validate_commit_file(self, path: str, content: str) -> str | None:
        """Return a rejection reason if a file scheduled for Git commit contains real secrets or reverse-shell code."""
        if not self._enabled:
            return None

        secret_types = self._secret_scanner.find_secret_types(content)
        if secret_types:
            return (
                f"Refused commit for '{path}': detected hardcoded secret(s) "
                f"({', '.join(secret_types)}). Externalize credentials to environment variables or Secrets."
            )

        for code, _severity, message, pattern in _UNSAFE_CODE_RULES:
            if code in _HIGH_RISK_COMMIT_CODES and pattern.search(content):
                return f"Refused commit for '{path}': {message}"
        return None

    @staticmethod
    def _collect_rule_warnings(
        text: str,
        *,
        location: str,
        out: list[SecurityWarning],
    ) -> None:
        for code, severity, message, pattern in _UNSAFE_CODE_RULES:
            if pattern.search(text):
                out.append(
                    SecurityWarning(
                        code=code,
                        severity=severity,
                        message=message,
                        location=location,
                    )
                )

