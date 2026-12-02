from __future__ import annotations

import logging
import signal
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from typing import Any

from app.config import get_settings
from app.model_weights import refresh_yolo_weights
from app.pipeline.runner import run_pipeline_job
from app.queue import make_geometry_queue
from app.services.runpod_inference import try_runpod_job
from app.state import make_state_store
from app.storage import make_storage
from app.worker.batch import (
    SAM_BATCH_WATCH_INTERVAL_SECONDS,
    submit_sam_batch,
    watch_sam_batch_jobs,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("canopy-geometry-worker")


def main() -> None:
    settings = get_settings()
    queue = make_geometry_queue(settings)
    storage = make_storage(settings)
    state = make_state_store(settings)
    logger.info("Geometry worker started with storage=%s state=%s", settings.storage_backend, settings.state_backend)
    if not settings.runpod_serverless_enabled:
        _refresh_yolo_weights(settings, force=True)

    stop = threading.Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_args: stop.set())
    _dispatch_messages(queue, settings, storage, state, stop)


def _dispatch_messages(queue: Any, settings: Any, storage: Any, state: Any, stop: threading.Event) -> None:
    # Only remote inference is parallelized. Local model/SAM execution keeps
    # its existing single-worker behavior and GPU memory requirements.
    concurrency = settings.geometry_worker_concurrency if settings.runpod_serverless_enabled else 1
    logger.info("Dispatching with concurrency=%s", concurrency)
    with ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="canopy-job") as executor:
        pending = set()
        next_sam_batch_watch = 0.0
        next_yolo_refresh = 0.0
        while not stop.is_set():
            pending = {future for future in pending if not future.done()}
            if len(pending) >= concurrency:
                wait(pending, timeout=1, return_when=FIRST_COMPLETED)
                continue
            next_yolo_refresh = _refresh_yolo_weights_when_due(next_yolo_refresh, settings)
            next_sam_batch_watch = _watch_sam_batch_when_due(next_sam_batch_watch, settings, state, queue)
            message = queue.receive(wait_seconds=1)
            if message is not None:
                pending.add(executor.submit(_process_message, message, queue, settings, storage, state))


def _process_message(message: Any, queue: Any, settings: Any, storage: Any, state: Any) -> None:
    finished = threading.Event()
    def renew_lease():
        while not finished.wait(30):
            try:
                queue.renew(message)
            except Exception:
                logger.exception("Could not renew queue lease job_id=%s", _message_job_id(message))
    renewer = threading.Thread(target=renew_lease, daemon=True)
    if hasattr(queue, "renew"):
        renewer.start()
    try:
        _handle_message(message, settings, storage, state)
    except Exception as error:
        logger.exception("Job failed job_id=%s", _message_job_id(message))
        try:
            def fail(record):
                record.update(status="failed", stage="failed", error=str(error))
            state.update(_message_job_id(message), fail)
        except Exception:
            logger.exception("Could not persist failure; retaining queue message")
            return
    finally:
        finished.set()
    queue.delete(message)


def _refresh_yolo_weights(settings: Any, *, force: bool = False) -> None:
    try:
        for message in refresh_yolo_weights(settings, force=force):
            logger.info(message)
    except Exception:
        # The global hot-refresh path is legacy compatibility. Job-scoped
        # references materialize independently, and geometry-only work should
        # remain available through transient registry failures.
        logger.exception("YOLO weight refresh failed; worker will continue")


def _refresh_yolo_weights_when_due(next_refresh: float, settings: Any) -> float:
    if getattr(settings, "runpod_serverless_enabled", False) or not getattr(settings, "yolo_remote_enabled", False):
        return next_refresh
    now = time.time()
    if now < next_refresh:
        return next_refresh
    _refresh_yolo_weights(settings)
    return now + max(int(getattr(settings, "yolo_checkpoint_refresh_seconds", 60)), 1)


def _watch_sam_batch_when_due(next_watch: float, settings: Any, state: Any, queue: Any) -> float:
    now = time.time()
    if now < next_watch:
        return next_watch
    try:
        watch_sam_batch_jobs(settings, state, queue)
    except Exception:
        logger.exception("SAM Batch watcher failed")
    return now + SAM_BATCH_WATCH_INTERVAL_SECONDS


def _handle_message(message: Any, settings: Any, storage: Any, state: Any) -> None:
    job_id = _message_job_id(message)
    logger.info("Processing job_id=%s", job_id)

    record = state.get(job_id)
    if record and record.get("status") in {"completed", "failed"}:
        logger.info("Skipping terminal job_id=%s status=%s", job_id, record.get("status"))
        return

    if message.body.get("operation") == "prepare_document":
        from app.services.documents import prepare_queued_document
        prepare_queued_document(job_id, make_geometry_queue(settings))
        return

    if not submit_sam_batch(job_id, settings) and not try_runpod_job(job_id, settings, storage, state):
        run_pipeline_job(job_id, settings, storage, state)
    logger.info("Finished message for job_id=%s", job_id)


def _message_job_id(message: Any) -> str:
    try:
        return str(message.body["job_id"])
    except Exception:
        return "<unknown>"


if __name__ == "__main__":
    main()
