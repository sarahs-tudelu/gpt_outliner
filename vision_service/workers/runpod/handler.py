from __future__ import annotations

import base64
import hashlib
import os
import re
import tempfile
from pathlib import Path
from typing import Any
from io import BytesIO
from urllib import parse, request

from PIL import Image

from app.config import Settings
from app.model_catalog import catalog_entry, catalog_reference, verify_checkpoint as _verify_checkpoint
from app.models import JobConfig, JobRecord, ModelReference, calibrated_render_dpi
from app.pipeline.runner import run_pipeline_job
from app.pipeline.runner import _yolo_settings_for_job
from app.pipeline.runner import run_routed_yolo_parts
from app.pipeline.view_routing import classify_view_family
from app.pipeline.system_context import prepare_classification_context
from app.pipeline.pdf_extract import render_and_extract
from app.pipeline.text_preprocess import read_luna_tiles, MAX_TILES_PER_REQUEST, READING_TILE_SIZE
from app.pipeline.masks import encode_mask_png
from app.pipeline.yolo import run_yolo_segmentation, cuda_model_metrics
from app.state import FileStateStore, utc_now
from app.storage import LocalObjectStorage

MAX_PDF_BYTES = 14 * 1024 * 1024
MAX_FILE_TRANSPORT_BYTES = 64 * 1024 * 1024
MODEL_PATH = Path(os.environ.get("CANOPY_YOLO_MODEL_PATH", "/app/model/weights/canopy-yolo.pt"))


def handler(job: dict[str, Any]) -> dict[str, Any]:
    payload = job.get("input")
    if not isinstance(payload, dict):
        raise ValueError("input must be an object")

    if payload.get("operation") == "canopy_view_regions":
        from app.pipeline.view_localization import read_view_regions
        import json
        encoded = payload.get("png_base64")
        if not isinstance(encoded, str) or len(encoded) > 9 * 1024 * 1024:
            raise ValueError("Invalid view routing image payload")
        if len(json.dumps(payload.get("context") or {})) > 200_000:
            raise ValueError("Invalid view routing context size")
        with Image.open(BytesIO(base64.b64decode(encoded, validate=True))) as preview:
            if preview.format != "PNG" or not 0 < preview.width <= 4096 or not 0 < preview.height <= 4096:
                raise ValueError("Invalid view routing image size")
            preview.verify()
        return read_view_regions(payload, Settings())

    if payload.get("operation") == "canopy_text_anchors":
        tiles = payload.get("tiles")
        if not isinstance(tiles, list) or not 1 <= len(tiles) <= MAX_TILES_PER_REQUEST:
            raise ValueError("Invalid PDF text-reading tiles")
        identifiers = set()
        for tile in tiles:
            if not isinstance(tile, dict) or type(tile.get("id")) is not int or not 0 <= tile["id"] < 16 or tile["id"] in identifiers:
                raise ValueError("Invalid PDF text-reading tile identifier")
            identifiers.add(tile["id"])
            encoded = tile.get("png_base64")
            if not isinstance(encoded, str) or len(encoded) > 4 * 1024 * 1024:
                raise ValueError("Invalid PDF text-reading tile payload")
            try:
                image_bytes = base64.b64decode(encoded, validate=True)
                with Image.open(BytesIO(image_bytes)) as image:
                    if image.format != "PNG" or not 0 < image.width <= READING_TILE_SIZE or not 0 < image.height <= READING_TILE_SIZE:
                        raise ValueError("Invalid PDF text-reading tile size")
                    image.verify()
            except Exception:
                raise ValueError("Invalid PDF text-reading tile image") from None
        return read_luna_tiles(tiles, Settings())

    pdf_bytes = _download_pdf(payload) if payload.get("pdf_url") is not None else _decode_pdf(payload.get("pdf_base64"))
    runpod_job_id = _safe_job_id(str(job.get("id") or "runpod-job"))
    model_reference = _optional_model_reference(payload.get("model_reference"))
    view_family = _view_family(payload.get("view_family"))
    model_path = MODEL_PATH
    if Settings().runpod_model_catalog_enabled:
        if model_reference is None:
            raise ValueError("A valid immutable model_reference is required")
        # Verify the requested checkpoint first; auto view routing resolves
        # additional families from the immutable baked catalog.
        entry = catalog_entry(model_reference.key, "plan_v1" if view_family == "plan" else None)
        if model_reference.sha256 != entry["sha256"] or model_reference.size != entry["size"]:
            raise ValueError("Requested model identity does not match the baked checkpoint")
        model_path = MODEL_PATH.parent / entry["filename"]
        _verify_checkpoint(str(model_path), entry["sha256"], entry["size"])
        # Never trust caller-supplied inference settings or echo an unverified identity.
        baked = catalog_reference(entry, "baked")
        model_reference = model_reference.model_copy(update={
            "inference": baked.inference,
            "family": baked.family,
            "requires_review": baked.requires_review,
        })

    with tempfile.TemporaryDirectory(prefix=f"canopy-{runpod_job_id}-") as raw_directory:
        directory = Path(raw_directory)
        storage = LocalObjectStorage(directory / "objects")
        state = FileStateStore(directory / "jobs.json")
        pdf_key = f"jobs/{runpod_job_id}/input.pdf"
        storage.put_bytes(pdf_key, pdf_bytes, "application/pdf")

        record = JobRecord(
            job_id=runpod_job_id,
            config=JobConfig(
                job_id=runpod_job_id,
                pdf_key=pdf_key,
                page_number=1,
                dpi=_bounded_int(payload.get("dpi"), default=200, minimum=72, maximum=400),
                sam_mode="vision_yolo",
                view_family=view_family,
                text_prompts=_text_prompts(payload.get("text_prompts")),
                model_reference=model_reference,
                document_context=_document_context(payload.get("document_context")),
            ),
            artifacts={},
            created_at=utc_now(),
            updated_at=utc_now(),
        )
        record.config.dpi = calibrated_render_dpi(record.config.dpi, record.config.sam_mode, model_reference)
        state.put(record.model_dump(mode="json"))
        settings = Settings(
            data_dir=directory,
            storage_backend="local",
            state_backend="file",
            queue_backend="local",
            yolo_enabled=True,
            yolo_require_cuda=True,
            runpod_serverless_enabled=False,
            yolo_remote_enabled=False,
            yolo_model_path=model_path,
            sam3_enabled=False,
        )
        if payload.get("operation") == "yolo_parts":
            bundle, page_png = render_and_extract(pdf_bytes, 1, record.config.dpi, settings=settings,
                                                 document_context=record.config.document_context,
                                                 document_page_number=(record.config.document_context or {}).get("current_page_number", 1))
            from app.pipeline.view_localization import routed_family
            if view_family == "auto" and "plan" in routed_family(bundle, "auto")["detector_families"]:
                plan_dpi = catalog_entry("auto_latest", "plan_v1")["inference"]["render_dpi"]
                if record.config.dpi != plan_dpi:
                    from app.pipeline.document_context import describe_page
                    current_page = int(bundle.get("document_page_number") or 1)
                    cached = {**describe_page(bundle), "inference_texts": bundle["texts"], "page_number": current_page}
                    context = {**(record.config.document_context or {}), "pages": [
                        p for p in (record.config.document_context or {}).get("pages", []) if p["page_number"] != current_page] + [cached]}
                    record.config.dpi = plan_dpi
                    bundle, page_png = render_and_extract(pdf_bytes, 1, plan_dpi, settings=settings,
                        document_context=context, document_page_number=current_page)
            candidates, logs, metrics = run_routed_yolo_parts(
                Image.open(BytesIO(page_png)).convert("RGB"), bundle,
                settings, model_reference, model_path, view_family,
            )
            for candidate in candidates:
                mask = candidate.pop("mask", None)
                if mask is not None:
                    candidate["mask_png_base64"] = base64.b64encode(encode_mask_png(mask)).decode("ascii")
            return {"candidates": candidates, "logs": logs,
                    "metrics": {**metrics, "inference_render_dpi": record.config.dpi},
                    "model_reference": model_reference.model_dump(mode="json") if model_reference else None}
        geojson = run_pipeline_job(
            runpod_job_id,
            settings,
            storage,
            state,
            model_path_override=model_path,
        )
        completed = state.get(runpod_job_id) or {}
        overlay_key = str((completed.get("artifacts") or {}).get("overlay") or "")
        if not overlay_key:
            raise RuntimeError("pipeline did not produce an overlay")
        overlay_base64 = base64.b64encode(storage.get_bytes(overlay_key)).decode("ascii")
        metrics = completed.get("metrics") or {}
        return {
            "geojson": geojson,
            "overlay_base64": overlay_base64,
            "metrics": metrics,
            "logs": completed.get("logs") or [],
            "operational_warnings": completed.get("operational_warnings") or [],
            "model_reference": model_reference.model_dump(mode="json") if model_reference else None,
        }


def _cuda_skip_metrics() -> dict[str, Any]:
    """Report GPU runtime availability without claiming that YOLO executed."""
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("The extraction worker must have a CUDA GPU")
    device = torch.cuda.current_device()
    return {"yolo_execution_skipped": True, "yolo_skip_reason": "plan_checkpoint_unavailable",
            "gpu_runtime_device": f"cuda:{device}", "gpu_runtime_gpu_name": torch.cuda.get_device_name(device),
            "torch_version": torch.__version__, "cuda_version": torch.version.cuda}


class _NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("PDF transport redirects are not allowed")


def _download_pdf(payload: dict[str, Any]) -> bytes:
    """Read a checksum-bound private S3 object, never an arbitrary network URL."""
    url = payload.get("pdf_url")
    size, digest = payload.get("pdf_size"), payload.get("pdf_sha256")
    if not isinstance(url, str) or payload.get("pdf_base64"):
        raise ValueError("Provide exactly one PDF transport")
    parsed = parse.urlsplit(url)
    host = parsed.hostname or ""
    allowed = re.fullmatch(r"[a-z0-9][a-z0-9.-]*\.s3(?:[.-][a-z0-9-]+)?\.amazonaws\.com", host)
    if (parsed.scheme != "https" or not allowed or parsed.port not in (None, 443)
            or parsed.username or parsed.password or parsed.fragment):
        raise ValueError("PDF transport must use an HTTPS S3 object URL")
    if (type(size) is not int or not 0 < size <= MAX_FILE_TRANSPORT_BYTES
            or not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest)):
        raise ValueError("Invalid PDF transport size or checksum")
    try:
        with request.build_opener(_NoRedirect()).open(url, timeout=60) as response:
            data = response.read(size + 1)
    except Exception as exc:
        # HTTP client exceptions may contain signed URL credentials.
        raise RuntimeError(f"PDF object download failed ({type(exc).__name__})") from None
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("PDF object size or checksum does not match")
    if not data.startswith(b"%PDF-"):
        raise ValueError("PDF object must contain a PDF")
    return data


def _decode_pdf(value: Any) -> bytes:
    if not isinstance(value, str) or not value:
        raise ValueError("pdf_base64 is required")
    try:
        pdf_bytes = base64.b64decode(value, validate=True)
    except ValueError as error:
        raise ValueError("pdf_base64 is invalid") from error
    if not pdf_bytes.startswith(b"%PDF"):
        raise ValueError("pdf_base64 must contain a PDF")
    if len(pdf_bytes) > MAX_PDF_BYTES:
        raise ValueError(f"PDF exceeds the {MAX_PDF_BYTES}-byte RunPod limit")
    return pdf_bytes


def _safe_job_id(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9_-]+", "-", value).strip("-")
    return normalized[:96] or "runpod-job"


def _optional_model_reference(value: Any) -> ModelReference | None:
    if not isinstance(value, dict):
        return None
    try:
        return ModelReference.model_validate(value)
    except Exception:
        return None


def _view_family(value: Any) -> str:
    family = str(value or "auto").strip().lower()
    if family not in {"auto", "elevation", "plan"}:
        raise ValueError("view_family must be auto, elevation, or plan")
    return family


def _document_context(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    import json
    if not isinstance(value, dict) or len(json.dumps(value).encode()) > 2_000_000:
        raise ValueError("Invalid drawing-set context")
    pages = value.get("pages")
    if not isinstance(pages, list) or not 1 <= len(pages) <= 200:
        raise ValueError("Drawing-set context must contain 1..200 pages")
    for page in pages:
        if not isinstance(page, dict) or type(page.get("page_number")) is not int or page["page_number"] < 1:
            raise ValueError("Invalid context page")
        labels = page.get("labels") or []
        if not isinstance(labels, list) or len(labels) > 160:
            raise ValueError("Invalid context labels")
        for label in labels:
            if not isinstance(label, dict) or not isinstance(label.get("text"), str) or len(label["text"]) > 2000:
                raise ValueError("Invalid context label")
            bbox = label.get("bbox")
            if not isinstance(bbox, list) or len(bbox) != 4 or not all(type(v) in (int, float) for v in bbox):
                raise ValueError("Invalid context label coordinates")
    return value


def _bounded_int(value: Any, *, default: int, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    return max(minimum, min(maximum, parsed))


def _text_prompts(value: Any) -> list[str]:
    if not isinstance(value, list):
        return ["canopy", "awning", "metal canopy"]
    prompts = [str(item).strip() for item in value if str(item).strip()]
    return prompts[:12] or ["canopy", "awning", "metal canopy"]


if __name__ == "__main__":
    import runpod

    runpod.serverless.start({"handler": handler})
