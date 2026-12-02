"""Keep VECTRIM's extraction protocol and add GPU YOLO inference to its endpoint.

The Canopy runtime is isolated in a subprocess because both applications use
the Python package name `app`. Extraction calls its local Canopy API so a busy
extraction worker never submits a child job to its own RunPod queue.
"""
from __future__ import annotations

import atexit
import json
import os
import subprocess
import tempfile
import threading
import time
from typing import Any
from urllib import error, request

LOCAL_API = "http://127.0.0.1:8766"
_process: subprocess.Popen | None = None
_data_directory: tempfile.TemporaryDirectory | None = None
_startup_lock = threading.Lock()


def _start_canopy() -> None:
    global _process, _data_directory
    with _startup_lock:
        if _process is not None and _process.poll() is None:
            return
        if _data_directory is not None:
            _data_directory.cleanup()
        _data_directory = tempfile.TemporaryDirectory(prefix="canopy-embedded-")
        environment = {**os.environ,
            "CANOPY_DATA_DIR": _data_directory.name,
            "CANOPY_STORAGE_BACKEND": "local", "CANOPY_STATE_BACKEND": "file",
            "CANOPY_QUEUE_BACKEND": "local", "CANOPY_RUN_INLINE": "true",
            "CANOPY_RUNPOD_SERVERLESS_ENABLED": "false",
            "CANOPY_RUNPOD_MODEL_CATALOG_ENABLED": "true",
            "CANOPY_RUNPOD_ENDPOINT_ID": "1b6u4h2ucsnxqp",
            "CANOPY_YOLO_REQUIRE_CUDA": "true", "CANOPY_YOLO_ENABLED": "true",
            "CANOPY_YOLO_REMOTE_ENABLED": "false", "CANOPY_SAM3_ENABLED": "false",
            "CANOPY_YOLO_MODEL_PATH": "/opt/canopy/model/weights/canopy-3-class.pt",
            "CANOPY_YOLO_TILE_SIZE": "2560", "CANOPY_YOLO_TILE_IMGSZ": "2560",
            "CANOPY_YOLO_TILE_BATCH": "1", "CANOPY_YOLO_TILE_INCLUDE_FULL_PAGE": "true",
            "CANOPY_STALE_JOB_SECONDS": "1200", "PYTHONPATH": "/opt/canopy",
        }
        _process = subprocess.Popen(
            ["/opt/canopy-venv/bin/python", "-m", "uvicorn", "embedded_api:app",
             "--host", "127.0.0.1", "--port", "8766", "--no-access-log"],
            cwd="/opt/canopy", env=environment,
        )
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            if _process.poll() is not None:
                raise RuntimeError("Embedded Canopy GPU API exited during startup")
            try:
                with request.urlopen(LOCAL_API + "/health", timeout=2) as response:
                    if response.status == 200:
                        return
            except OSError:
                time.sleep(0.25)
        _stop_canopy()
        raise TimeoutError("Embedded Canopy GPU API did not become healthy")


def _stop_canopy() -> None:
    global _process, _data_directory
    if _process is not None and _process.poll() is None:
        _process.terminate()
        try:
            _process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            _process.kill()
            _process.wait(timeout=5)
    _process = None
    if _data_directory is not None:
        _data_directory.cleanup()
        _data_directory = None


atexit.register(_stop_canopy)


def handler(job: dict[str, Any]) -> dict[str, Any]:
    payload = job.get("input")
    if not isinstance(payload, dict):
        raise ValueError("input must be an object")
    _start_canopy()
    if payload.get("operation") in {"canopy_yolo", "yolo_parts", "canopy_text_anchors", "canopy_view_regions"}:
        http_request = request.Request(LOCAL_API + "/gpu-inference",
            data=json.dumps(job).encode(), headers={"Content-Type": "application/json"})
        try:
            with request.urlopen(http_request, timeout=900) as response:
                return json.load(response)
        except error.HTTPError as exc:
            try:
                detail = json.loads(exc.read(4096)).get("error", {})
                message = detail.get("message") if isinstance(detail, dict) else None
            except (ValueError, AttributeError):
                message = None
            raise RuntimeError(message[:1000] if isinstance(message, str) else f"Embedded Canopy HTTP {exc.code}") from None
    if payload.get("operation") is not None:
        raise ValueError("Unknown GPU inference operation")

    # Set this before importing the existing service, and preserve its complete
    # credentials, validation, warmup, extraction and state-upload behavior.
    os.environ["CANOPY_API_URL"] = LOCAL_API
    os.environ["VECTRIM_CANOPY_OUTLINER_API_URL"] = LOCAL_API
    from app.vectrim.runpod_handler import handler as extraction_handler

    try:
        return extraction_handler(job)
    finally:
        if payload.get("warmup") is not True:
            # Extraction has copied/uploaded its artifacts. Reclaim temporary
            # PDFs and renders before another document uses this warm worker.
            _stop_canopy()


if __name__ == "__main__":
    import runpod

    runpod.serverless.start({"handler": handler})
