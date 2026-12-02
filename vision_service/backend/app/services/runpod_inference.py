from __future__ import annotations

import base64
import hashlib
import json
import threading
import time
from typing import Any
from urllib import error, parse, request

import fitz

from ..config import Settings
from ..model_catalog import catalog_entry
from ..state import StateStore, utc_now
from ..storage import ObjectStorage
from ..remote_errors import safe_error_detail
from ..pipeline.document_context import NATIVE_PDF_LOCK

RUNPOD_MODE = "vision_yolo"
MAX_FILE_TRANSPORT_BYTES = 64 * 1024 * 1024
_PDF_LOCK = NATIVE_PDF_LOCK


def model_document_context(context: dict[str, Any], page_number: int) -> dict[str, Any]:
    # Keep all cross-sheet semantic anchors, but dense OCR and viewport geometry
    # are only inputs for their own page, never duplicated into every GPU request.
    shared_keys = {"page_number", "sheet_code", "sheet_title", "view_family", "labels", "label_selection", "labels_truncated"}
    return {**context, "current_page_number": page_number,
            "pages": [page if page["page_number"] == page_number else {k:v for k,v in page.items() if k in shared_keys}
                      for page in context.get("pages", [])]}


def try_runpod_job(
    job_id: str,
    settings: Settings,
    storage: ObjectStorage,
    state: StateStore,
) -> bool:
    """Run an eligible YOLO job on RunPod.

    A configured RunPod route is authoritative for ``vision_yolo`` jobs.  A
    remote failure is recorded as a terminal job failure instead of silently
    running the model on an AWS worker.
    """

    record = state.get(job_id)
    if not record:
        return False
    config = record.get("config")
    if not isinstance(config, dict) or config.get("sam_mode") != RUNPOD_MODE:
        return False
    if not settings.runpod_serverless_enabled:
        return False
    if not _supports_record(record, settings):
        _mark_runpod_failed(
            job_id,
            RuntimeError("RunPod is required for vision_yolo, but this job is not compatible with the configured endpoint."),
            state,
        )
        return True

    started = time.perf_counter()
    try:
        payload = {
            "input": {
                "pdf_base64": "",
                "operation": "canopy_yolo",
                "dpi": int(config.get("dpi") or 200),
                "text_prompts": list(config.get("text_prompts") or []),
                "model_reference": config.get("model_reference"),
                "view_family": str(config.get("view_family") or "auto"),
                "document_context": (model_document_context(storage.get_json(config["document_context_key"]), int(config.get("page_number") or 1))
                                     if config.get("document_context_key") else config.get("document_context")),
            },
            "policy": {
                "executionTimeout": settings.runpod_timeout_seconds * 1000,
                "ttl": (
                    settings.runpod_queue_timeout_seconds
                    + settings.runpod_timeout_seconds
                    + 60
                )
                * 1000,
            },
        }
        # The provider caps the complete JSON request, not the decoded PDF.
        overhead = len(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
        request_limit = settings.runpod_max_request_bytes
        pdf_limit = min(settings.runpod_max_pdf_bytes, max(0, (request_limit - overhead) // 4 * 3))
        # MuPDF is not thread safe. Serialize page preparation while allowing
        # remote inference requests to run concurrently.
        file_transport_key = f"jobs/{job_id}/runpod-input.pdf"
        expires = settings.runpod_queue_timeout_seconds + settings.runpod_timeout_seconds + 300
        file_url = storage.signed_read_url(file_transport_key, expires)
        with storage.materialized_file(str(config["pdf_key"])) as source, _PDF_LOCK:
            page_pdf, page_png = _single_page_artifacts(
                source,
                int(config.get("page_number") or 1),
                int(config.get("dpi") or 200),
                max_pdf_bytes=MAX_FILE_TRANSPORT_BYTES if file_url else pdf_limit,
            )
        if len(page_pdf) > pdf_limit and file_url:
            # Preserve the original vector/text page instead of downsampling it
            # merely to fit the provider's JSON transport envelope.
            storage.put_bytes(file_transport_key, page_pdf, "application/pdf")
            payload["input"].pop("pdf_base64")
            payload["input"].update(pdf_url=file_url, pdf_sha256=hashlib.sha256(page_pdf).hexdigest(),
                                   pdf_size=len(page_pdf))
        else:
            payload["input"]["pdf_base64"] = base64.b64encode(page_pdf).decode("ascii")
        request_size = len(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
        if request_size > request_limit:
            raise ValueError(f"Encoded RunPod request is {request_size} bytes; limit is {request_limit} bytes")
        _mark_runpod_started(job_id, settings, state)
        result = _post_runpod(settings, payload)
        state.update(job_id, lambda record: record.setdefault("metrics", {}).update(
            runpod_job_id=result.get("id"), runpod_status=result.get("status"),
            input_transport="signed_object" if "pdf_url" in payload["input"] else "inline"))
        output = _validated_output(result, config.get("model_reference"), require_cuda=settings.runpod_require_cuda)
        actual_dpi = int((output.get("metrics") or {}).get("inference_render_dpi") or config.get("dpi") or 200)
        if not 72 <= actual_dpi <= 400:
            raise ValueError("RunPod returned an invalid inference render DPI")
        if actual_dpi != int(config.get("dpi") or 200):
            # Auto-routing can discover a plan model's calibrated scale on the
            # worker. The saved preview must use the same frame as its boxes.
            with storage.materialized_file(str(config["pdf_key"])) as source, _PDF_LOCK:
                _, page_png = _single_page_artifacts(source, int(config.get("page_number") or 1), actual_dpi)
            state.update(job_id, lambda record: record["config"].update(dpi=actual_dpi))
        _complete_from_runpod(
            job_id,
            result,
            output,
            page_png,
            time.perf_counter() - started,
            settings,
            storage,
            state,
        )
        return True
    except Exception as exc:
        _mark_runpod_failed(job_id, exc, state)
        return True


def _supports_record(record: dict[str, Any], settings: Settings) -> bool:
    if not (
        settings.runpod_serverless_enabled
        and settings.runpod_api_key
        and settings.runpod_endpoint_id
        and settings.runpod_model_key
    ):
        return False
    config = record.get("config")
    if not isinstance(config, dict) or config.get("sam_mode") != RUNPOD_MODE:
        return False
    if int(config.get("dpi") or 200) > 400:
        return False
    reference = config.get("model_reference")
    if settings.runpod_model_catalog_enabled and isinstance(reference, dict):
        try:
            entry = catalog_entry(str(reference.get("key") or ""))
        except ValueError:
            return False
        return reference.get("sha256") == entry["sha256"] and reference.get("size") == entry["size"]
    return isinstance(reference, dict) and str(reference.get("key") or "") == settings.runpod_model_key


def _single_page_artifacts(
    pdf_bytes: bytes, page_number: int, dpi: int, *, max_pdf_bytes: int | None = None
) -> tuple[bytes, bytes]:
    from ..pipeline.document_context import open_source_pdf
    source = open_source_pdf(pdf_bytes)
    try:
        page_index = page_number - 1
        if page_index < 0 or page_index >= source.page_count:
            raise ValueError(f"page_number {page_number} is outside PDF page range 1..{source.page_count}")

        page = source.load_page(page_index)
        pixmap = page.get_pixmap(matrix=fitz.Matrix(dpi / 72.0, dpi / 72.0), alpha=False)
        page_png = pixmap.tobytes("png")
        page_width, page_height = page.rect.width, page.rect.height

        selected = fitz.open()
        try:
            selected.insert_pdf(source, from_page=page_index, to_page=page_index)
            page_pdf = selected.tobytes(garbage=3, deflate=True)
            if max_pdf_bytes is not None and len(page_pdf) > max_pdf_bytes:
                # Exported one-pagers can retain the original document's image
                # resources. Remove unused resources without altering pixels.
                selected[0].clean_contents()
                compact = selected.tobytes(garbage=4, deflate=True)
                with fitz.open(stream=compact, filetype="pdf") as checked:
                    identical = checked[0].get_pixmap(
                        matrix=fitz.Matrix(dpi / 72.0, dpi / 72.0), alpha=False
                    ).digest == pixmap.digest
                if identical and len(compact) <= max_pdf_bytes:
                    page_pdf = compact
                else:
                    # For vision-only inference, a lossless image PDF at the
                    # requested DPI preserves the same drawing and coordinates.
                    # The original upload and saved page preview stay untouched.
                    with fitz.open() as raster:
                        raster_page = raster.new_page(width=page_width, height=page_height)
                        raster_page.insert_image(raster_page.rect, stream=page_png)
                        page_pdf = raster.tobytes(garbage=4, deflate=True)
                if len(page_pdf) > max_pdf_bytes:
                    raise ValueError(
                        f"Lossless page payload is {len(page_pdf)} bytes after compaction; "
                        f"encoded request permits {max_pdf_bytes} PDF bytes"
                    )
        finally:
            selected.close()
    finally:
        source.close()
    return page_pdf, page_png


def _post_runpod(settings: Settings, payload: dict[str, Any]) -> dict[str, Any]:
    submitted = _runpod_request(settings, "run", payload)
    job_id = str(submitted.get("id") or "")
    if not job_id:
        raise RuntimeError("RunPod accepted no job ID")

    started = time.monotonic()
    queue_deadline = started + settings.runpod_queue_timeout_seconds
    execution_deadline = started + settings.runpod_queue_timeout_seconds + settings.runpod_timeout_seconds
    while True:
        result = _runpod_request(settings, f"status/{parse.quote(job_id, safe='')}")
        status = str(result.get("status") or "").upper()
        now = time.monotonic()
        if status in {"COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"}:
            return result
        if status == "IN_QUEUE" and now >= queue_deadline:
            _cancel_runpod(settings, job_id)
            raise TimeoutError(
                f"RunPod job {job_id} remained queued for "
                f"{settings.runpod_queue_timeout_seconds} seconds"
            )
        if now >= execution_deadline:
            _cancel_runpod(settings, job_id)
            raise TimeoutError(
                f"RunPod job {job_id} exceeded the "
                f"{settings.runpod_timeout_seconds}-second execution window"
            )
        time.sleep(2)


def _cancel_runpod(settings: Settings, job_id: str) -> None:
    try:
        _runpod_request(settings, f"cancel/{parse.quote(job_id, safe='')}", {})
    except Exception:
        pass


def _runpod_request(
    settings: Settings,
    operation: str,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    endpoint_id = parse.quote(str(settings.runpod_endpoint_id), safe="")
    url = f"https://api.runpod.ai/v2/{endpoint_id}/{operation}"
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8") if payload is not None else None
    http_request = request.Request(
        url,
        data=body,
        headers={
            "Authorization": str(settings.runpod_api_key),
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST" if payload is not None else "GET",
    )
    try:
        with request.urlopen(http_request, timeout=30) as response:
            value = json.loads(response.read().decode("utf-8"))
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:1000]
        raise RuntimeError(f"RunPod HTTP {exc.code}: {safe_error_detail(detail)}") from exc
    if not isinstance(value, dict):
        raise RuntimeError("RunPod returned a non-object response")
    return value


def _validated_output(
    result: dict[str, Any],
    expected_reference: dict[str, Any] | None,
    *, require_cuda: bool = False, require_artifacts: bool = True,
) -> dict[str, Any]:
    if str(result.get("status") or "").upper() != "COMPLETED":
        output = result.get("output")
        detail = safe_error_detail(result.get("error") or (output.get("error") if isinstance(output, dict) else None))
        identity = safe_error_detail(str(result.get("id") or "unknown"))
        raise RuntimeError(f"RunPod job {identity} did not complete: status={result.get('status') or 'unknown'}"
                           + (f"; {detail}" if detail else ""))
    output = result.get("output")
    if not isinstance(output, dict):
        raise RuntimeError("RunPod returned no output object")
    geojson = output.get("geojson")
    overlay_base64 = output.get("overlay_base64")
    if require_artifacts and (not isinstance(geojson, dict) or geojson.get("type") != "FeatureCollection"):
        raise RuntimeError("RunPod output is missing a GeoJSON FeatureCollection")
    if require_artifacts and not isinstance(overlay_base64, str):
        raise RuntimeError("RunPod output is missing overlay data")

    returned_reference = output.get("model_reference")
    expected_key = str((expected_reference or {}).get("key") or "")
    returned_key = str((returned_reference or {}).get("key") or "")
    if expected_key and returned_key != expected_key:
        raise RuntimeError(
            f"RunPod model mismatch: expected {expected_key}, returned {returned_key or '<missing>'}"
        )
    expected_sha = (expected_reference or {}).get("sha256")
    if expected_sha and (returned_reference or {}).get("sha256") != expected_sha:
        raise RuntimeError("RunPod model SHA-256 does not match the requested checkpoint")
    if require_cuda:
        _validate_cuda(output)
    return output


def _validate_cuda(output: dict[str, Any]) -> None:
    metrics = output.get("metrics") or {}
    if metrics.get("yolo_execution_skipped") is True:
        proposals = (output.get("geojson") or {}).get("features") if "geojson" in output else output.get("candidates")
        if (metrics.get("yolo_skip_reason") == "no_routed_drawings"
                and (metrics.get("view_localization") or {}).get("complete") is True
                and proposals == [] and str(metrics.get("gpu_runtime_device") or "").startswith("cuda:")
                and metrics.get("gpu_runtime_gpu_name")):
            return
        if (metrics.get("view_family") == "plan" and metrics.get("yolo_skip_reason") == "plan_checkpoint_unavailable"
                and proposals == [] and str(metrics.get("gpu_runtime_device") or "").startswith("cuda:")
                and metrics.get("gpu_runtime_gpu_name")):
            return
        raise RuntimeError("Invalid YOLO skip response; plan checkpoint absence may not hide detections or CPU execution")
    if not str(metrics.get("yolo_device") or "").startswith("cuda:") or not metrics.get("yolo_gpu_name"):
        raise RuntimeError("RunPod response lacks proof of YOLO execution on a CUDA GPU")


def run_remote_view_regions(reading: dict[str, Any], settings: Settings) -> dict[str, Any]:
    if not settings.runpod_serverless_enabled or not settings.runpod_api_key or not settings.runpod_endpoint_id:
        raise RuntimeError("Luna routing requires the configured extraction endpoint")
    payload = {"input": {"operation": "canopy_view_regions", **reading},
               "policy": {"executionTimeout": settings.runpod_timeout_seconds * 1000,
                          "ttl": (settings.runpod_queue_timeout_seconds + settings.runpod_timeout_seconds + 60) * 1000}}
    if len(json.dumps(payload).encode()) > settings.runpod_max_request_bytes:
        raise ValueError("Encoded view routing request exceeds the RunPod request limit")
    output = _validated_output(_post_runpod(settings, payload), None, require_artifacts=False)
    if output.get("model") != settings.view_localization_model:
        raise RuntimeError("Extraction endpoint returned a different view-routing model")
    return output


def run_remote_text_anchors(tiles: list[dict[str, Any]], settings: Settings) -> dict[str, Any]:
    """Reuse the extraction endpoint's OpenAI credential for PDF preprocessing."""
    from ..pipeline.text_preprocess import validate_readings

    if not settings.runpod_serverless_enabled or not settings.runpod_api_key or not settings.runpod_endpoint_id:
        raise RuntimeError("Luna preprocessing requires the configured extraction endpoint")
    payload = {"input": {"operation": "canopy_text_anchors", "tiles": tiles},
               "policy": {"executionTimeout": settings.runpod_timeout_seconds * 1000,
                          "ttl": (settings.runpod_queue_timeout_seconds + settings.runpod_timeout_seconds + 60) * 1000}}
    if len(json.dumps(payload).encode()) > settings.runpod_max_request_bytes:
        raise ValueError("Encoded text preprocessing request exceeds the RunPod request limit")
    result = _post_runpod(settings, payload)
    output = _validated_output(result, None, require_artifacts=False)
    if output.get("model") != settings.text_fallback_model:
        raise RuntimeError("Extraction endpoint returned a different text-reading model")
    return {**output, "lines": validate_readings(output, tiles)}


def run_remote_yolo_parts(pdf_bytes: bytes, config: Any, settings: Settings) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    """Route the YOLO stage of hybrid/inline pipelines to the same GPU worker."""
    from io import BytesIO
    import numpy as np
    from PIL import Image

    if not _supports_record({"config": {**config.model_dump(mode="json"), "sam_mode": RUNPOD_MODE}}, settings):
        raise RuntimeError("YOLO requires a compatible RunPod GPU endpoint and immutable checkpoint")
    payload = {"input": {"operation": "yolo_parts", "pdf_base64": "",
                         "dpi": config.dpi, "model_reference": config.model_reference.model_dump(mode="json"),
                         "view_family": config.view_family,
                         "document_context": config.document_context},
               "policy": {"executionTimeout": settings.runpod_timeout_seconds * 1000,
                          "ttl": (settings.runpod_queue_timeout_seconds + settings.runpod_timeout_seconds + 60) * 1000}}
    overhead = len(json.dumps(payload).encode())
    pdf_limit = min(settings.runpod_max_pdf_bytes, max(0, (settings.runpod_max_request_bytes - overhead) // 4 * 3))
    with _PDF_LOCK:
        page_pdf, _ = _single_page_artifacts(pdf_bytes, config.page_number, config.dpi, max_pdf_bytes=pdf_limit)
    payload["input"]["pdf_base64"] = base64.b64encode(page_pdf).decode("ascii")
    if len(json.dumps(payload).encode()) > settings.runpod_max_request_bytes:
        raise ValueError("Encoded YOLO request exceeds the RunPod request limit")
    result = _post_runpod(settings, payload)
    output = _validated_output(result, config.model_reference.model_dump(mode="json"), require_cuda=True, require_artifacts=False)
    candidates = output.get("candidates")
    if not isinstance(candidates, list):
        raise RuntimeError("RunPod returned no YOLO candidates")
    for candidate in candidates:
        encoded = candidate.pop("mask_png_base64", None)
        candidate["mask"] = np.asarray(Image.open(BytesIO(base64.b64decode(encoded, validate=True)))) if encoded else None
    metrics = {**output["metrics"], "inference_provider": "runpod_serverless", "runpod_endpoint_id": settings.runpod_endpoint_id,
               "runpod_job_id": result.get("id")}
    return candidates, output.get("logs") or [], metrics


def _mark_runpod_started(job_id: str, settings: Settings, state: StateStore) -> None:
    def mutate(record: dict[str, Any]) -> None:
        record["status"] = "running"
        record["stage"] = "runpod_serverless"
        record["progress"] = 20
        record.setdefault("logs", []).append(
            f"Routing eligible YOLO job through RunPod endpoint {settings.runpod_endpoint_id}."
        )

    state.update(job_id, mutate)


def _mark_runpod_failed(job_id: str, exc: Exception, state: StateStore) -> None:
    def mutate(record: dict[str, Any]) -> None:
        message = f"RunPod serverless inference failed: {safe_error_detail(str(exc))}"
        record.setdefault("logs", []).append(message)
        record.setdefault("operational_warnings", []).append(message)
        record["status"] = "failed"
        record["stage"] = "failed"
        record["error"] = message

    try:
        state.update(job_id, mutate)
    except KeyError:
        return


def _complete_from_runpod(
    job_id: str,
    result: dict[str, Any],
    output: dict[str, Any],
    page_png: bytes,
    elapsed: float,
    settings: Settings,
    storage: ObjectStorage,
    state: StateStore,
) -> None:
    prefix = f"jobs/{job_id}"
    page_key = f"{prefix}/page.png"
    result_key = f"{prefix}/result.geojson"
    overlay_key = f"{prefix}/overlay.png"
    diagnostics_key = f"{prefix}/diagnostics.json"
    geojson = output["geojson"]
    overlay = base64.b64decode(str(output["overlay_base64"]), validate=True)
    if not overlay.startswith(b"\x89PNG\r\n\x1a\n"):
        raise RuntimeError("RunPod overlay is not a PNG")

    storage.put_bytes(page_key, page_png, "image/png")
    storage.put_json(result_key, geojson)
    storage.put_bytes(overlay_key, overlay, "image/png")
    storage.put_json(
        diagnostics_key,
        {
            "provider": "runpod_serverless",
            "endpoint_id": settings.runpod_endpoint_id,
            "runpod_job_id": result.get("id"),
            "delay_ms": result.get("delayTime"),
            "execution_ms": result.get("executionTime"),
            "model_reference": output.get("model_reference"),
            "metrics": output.get("metrics") or {},
            "completed_at": utc_now(),
        },
    )

    def complete(record: dict[str, Any]) -> None:
        output_metrics = output.get("metrics")
        metrics = record.setdefault("metrics", {})
        if isinstance(output_metrics, dict):
            metrics.update(output_metrics)
        metrics.update(
            {
                "completed_at": utc_now(),
                "pipeline_seconds": round(elapsed, 3),
                "detections_count": len(geojson.get("features") or []),
                "model_reference": record.get("config", {}).get("model_reference"),
                "inference_provider": "runpod_serverless",
                "runpod_endpoint_id": settings.runpod_endpoint_id,
                "runpod_job_id": result.get("id"),
                "runpod_delay_ms": result.get("delayTime"),
                "runpod_execution_ms": result.get("executionTime"),
            }
        )
        record["status"] = "completed"
        record["error"] = None
        record["stage"] = "completed"
        record["progress"] = 100
        record.setdefault("logs", []).extend(str(item) for item in (output.get("logs") or []))
        record.setdefault("logs", []).append(f"RunPod pipeline completed in {elapsed:.2f}s.")
        record.setdefault("operational_warnings", []).extend(
            str(item) for item in (output.get("operational_warnings") or [])
        )
        record.setdefault("artifacts", {}).update(
            {
                "page_render": page_key,
                "result": result_key,
                "overlay": overlay_key,
                "diagnostics": diagnostics_key,
            }
        )

    state.update(job_id, complete)
