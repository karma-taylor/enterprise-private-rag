"""Standalone background ingestion worker (`python -m app.worker`)."""
from __future__ import annotations

import logging
import signal
import sys

from .config import Settings
from .main import build_components


logging.basicConfig(level=logging.INFO, format="%(asctime)s [worker] %(levelname)s %(message)s")
logger = logging.getLogger("rag.worker")


def run_worker() -> None:
    settings = Settings()
    components = build_components(settings)
    queue = components["queue"]
    ingestion = components["ingestion"]
    running = True

    def _handle_stop(signum, frame):
        nonlocal running
        logger.info("Received stop signal %s, shutting down worker...", signum)
        running = False

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    logger.info("Enterprise RAG ingest worker started (backend=%s, redis=%s)", settings.storage_backend, bool(settings.redis_url))
    while running:
        item = queue.pop(timeout_seconds=2)
        if not item:
            continue
        job_id = item["job_id"]
        document_id = item["document_id"]
        logger.info("Processing ingest job=%s document=%s", job_id, document_id)
        try:
            res = ingestion.process_job(job_id=job_id, document_id=document_id)
            logger.info("Completed ingest job=%s chunks=%s", job_id, res["chunk_count"])
        except Exception as exc:
            logger.exception("Ingest job=%s failed: %s", job_id, exc)


if __name__ == "__main__":
    run_worker()
    sys.exit(0)
