"""Background worker process for scheduled and on-demand Trivy repository scans."""

from __future__ import annotations

import argparse
import asyncio
import signal
from contextlib import suppress

from app.config import Settings, get_settings
from app.core.logging import get_logger, setup_logging
from app.infrastructure.database import create_database
from app.infrastructure.github_app import GitHubAppClient
from app.infrastructure.llm_client import OpenAICompatibleLLMClient
from app.infrastructure.mcp_client import HTTPMCPClient
from app.services.scan_orchestrator import ScanOrchestrator

logger = get_logger("workers.scanner")


async def run_worker_tick(
    *,
    orchestrator: ScanOrchestrator,
    settings: Settings,
    database,
) -> int:
    """Claim queued manual runs and due scheduled repositories, executing up to concurrency limit."""
    if not database.enabled or not settings.scanner_enabled:
        return 0

    limit = max(1, settings.scanner_max_concurrent * 2)
    queued = await database.scans.claim_queued_scan_runs(limit=limit)
    due = await database.scans.claim_due_repos(limit=limit)
    batch = queued + due
    if not batch:
        return 0

    semaphore = asyncio.Semaphore(settings.scanner_max_concurrent)

    async def _run_bounded(item: dict) -> None:
        async with semaphore:
            await orchestrator.run_claimed_scan(item)

    await asyncio.gather(*(_run_bounded(item) for item in batch), return_exceptions=False)
    return len(batch)


async def run_scanner_worker(*, once: bool = False) -> None:
    """Initialize dependencies and run the scanner worker polling loop."""
    settings = get_settings()
    setup_logging(settings.log_level)

    if not settings.resolved_database_url:
        raise RuntimeError(
            "Scanner worker requires DATABASE_URL (or AUTH_MODE=github with DEFAULT_DATABASE_URL)."
        )

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop_event.set)

    mcp_client = HTTPMCPClient(settings)
    llm_client = OpenAICompatibleLLMClient(settings)
    github_app = GitHubAppClient(settings)

    async with create_database(settings) as database:
        orchestrator = ScanOrchestrator(
            settings=settings,
            database=database,
            mcp_client=mcp_client,
            llm_client=llm_client,
            github_app=github_app,
        )
        logger.info(
            "Scanner worker started | poll=%ss | min_interval=%sm | max_concurrent=%d",
            settings.scanner_poll_interval_seconds,
            settings.scanner_min_interval_minutes,
            settings.scanner_max_concurrent,
        )
        while not stop_event.is_set():
            try:
                processed = await run_worker_tick(
                    orchestrator=orchestrator,
                    settings=settings,
                    database=database,
                )
                if processed:
                    logger.info("Scanner tick processed %d job(s)", processed)
            except Exception as exc:
                logger.exception("Scanner worker tick failed: %s", exc)

            if once:
                break

            with suppress(TimeoutError):
                await asyncio.wait_for(
                    stop_event.wait(),
                    timeout=settings.scanner_poll_interval_seconds,
                )

    logger.info("Scanner worker stopped cleanly")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the automated Trivy repository scanner worker.")
    parser.add_argument("--once", action="store_true", help="Process one poll tick and exit.")
    args = parser.parse_args()
    asyncio.run(run_scanner_worker(once=args.once))


if __name__ == "__main__":
    main()

