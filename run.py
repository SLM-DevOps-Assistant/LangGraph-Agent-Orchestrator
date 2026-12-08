#!/usr/bin/env python3
"""CLI launcher for the Agent Orchestrator service."""

from __future__ import annotations

import argparse
import os
import sys

import uvicorn

# Ensure project root is on sys.path when invoked from outside the directory
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.config import get_settings  # noqa: E402


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Run the Agent Orchestrator gateway.")
    parser.add_argument("--host", "-H", default=settings.host, help="Bind host address.")
    parser.add_argument("--port", "-p", type=int, default=settings.port, help="Bind port.")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development.")
    parser.add_argument("--log-level", default=settings.log_level.lower(), help="Uvicorn log level.")
    args = parser.parse_args()

    uvicorn.run(
        "app.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level=args.log_level,
    )


if __name__ == "__main__":
    main()
