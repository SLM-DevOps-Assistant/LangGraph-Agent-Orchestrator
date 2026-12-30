"""Structured logging configuration."""

from __future__ import annotations

import logging
import sys

from app.security.secret_scanner import SecretMaskingLogFilter


def setup_logging(level: str = "INFO") -> None:
    """Configure uniform stdout logging with secret redaction across the orchestrator."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        stream=sys.stdout,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        force=True,
    )
    secret_filter = SecretMaskingLogFilter()
    root_logger = logging.getLogger()
    for handler in root_logger.handlers:
        handler.addFilter(secret_filter)


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced logger."""
    return logging.getLogger(f"agent_orchestrator.{name}")
