from __future__ import annotations

import uuid
from typing import Any

from fastapi import HTTPException, UploadFile

from ..dependencies import settings, state, storage
from ..model_weights import resolve_yolo_weight
from ..models import (
    ExemplarCoordinateSpace,
    ExemplarMetadata,
    JobConfig,
    JobRecord,
    ModelReference,
    SegmentationMode,
    ViewFamily,
    calibrated_render_dpi,
)
from ..state import utc_now
from .exemplars import build_exemplar_metadata, validate_exemplar_request

VISION_MODES = {"vision_yolo", "hybrid_vision_sam3"}
MIN_VISION_DPI = 200


def validate_create_job_request(
    file: UploadFile | None,
    s3_key: str | None,
    page_number: int,
    dpi: int,
) -> None:
    if not file and not s3_key:
        raise HTTPException(status_code=400, detail="Provide either a PDF upload or an existing s3_key/object key.")
    if page_number < 1:
        raise HTTPException(status_code=400, detail="page_number must be 1 or greater.")
    if dpi < 72 or dpi > 600:
        raise HTTPException(status_code=400, detail="dpi must be between 72 and 600.")
    if file and file.content_type and "pdf" not in file.content_type.lower():
        raise HTTPException(status_code=400, detail="Uploaded file must be a PDF.")


async def create_job_record(
    file: UploadFile | None,
    s3_key: str | None,
    page_number: int,
    dpi: int,
    sam_mode: SegmentationMode,
    text_prompts: list[str],
    exemplar_metadata: ExemplarMetadata | None,
    exemplar_pdf: UploadFile | None = None,
    exemplar_geojson: UploadFile | None = None,
    exemplar_page_number: int = 1,
    exemplar_coordinate_space: ExemplarCoordinateSpace = "image_px",
    model_ref: str | None = None,
    view_family: ViewFamily = "auto",
    document_id: str | None = None,
    document_context_key: str | None = None,
    model_reference_override: ModelReference | None = None,
) -> dict[str, Any]:
    resolved_model = model_reference_override or _resolve_job_model(model_ref, sam_mode, view_family)
    job_id = uuid.uuid4().hex
    pdf_key = await _store_input_pdf(job_id, file, s3_key)
    requested_dpi = dpi
    if sam_mode in VISION_MODES and dpi < MIN_VISION_DPI:
        dpi = MIN_VISION_DPI
    dpi = calibrated_render_dpi(dpi, sam_mode, resolved_model)
    validate_exemplar_request(exemplar_pdf, exemplar_geojson, exemplar_page_number)
    exemplar_metadata = await build_exemplar_metadata(
        job_id=job_id,
        exemplar_pdf=exemplar_pdf,
        exemplar_geojson=exemplar_geojson,
        exemplar_page_number=exemplar_page_number,
        dpi=dpi,
        coordinate_space=exemplar_coordinate_space,
        storage=storage(),
        existing=exemplar_metadata,
    )

    config = JobConfig(
        job_id=job_id,
        pdf_key=pdf_key,
        page_number=page_number,
        dpi=dpi,
        sam_mode=sam_mode,
        view_family=view_family,
        text_prompts=text_prompts,
        exemplar_metadata=exemplar_metadata,
        model_reference=resolved_model,
        document_id=document_id,
        document_context_key=document_context_key,
    )
    now = utc_now()
    record = JobRecord(
        job_id=job_id,
        status="queued",
        progress=0,
        stage="queued",
        config=config,
        logs=_initial_logs(requested_dpi, dpi, sam_mode, resolved_model),
        metrics={
            "model_reference": resolved_model.model_dump(mode="json", exclude_none=True)
            if resolved_model
            else None
        },
        created_at=now,
        updated_at=now,
    )
    state().put(record.model_dump(mode="json"))
    return {
        "job_id": job_id,
        "status": "queued",
        "model_reference": resolved_model.model_dump(mode="json", exclude_none=True) if resolved_model else None,
    }


def _initial_logs(
    requested_dpi: int,
    effective_dpi: int,
    sam_mode: SegmentationMode,
    model_reference: ModelReference | None,
) -> list[str]:
    logs: list[str] = []
    if requested_dpi != effective_dpi:
        if model_reference and model_reference.inference and model_reference.inference.render_dpi is not None:
            logs.append(f"Using checkpoint-calibrated {effective_dpi} DPI for {sam_mode} (requested {requested_dpi}).")
        else:
            logs.append(
                f"Raised DPI from {requested_dpi} to {effective_dpi} for {sam_mode}; "
                "the trained vision model expects higher-resolution elevation renders."
            )
    if model_reference:
        logs.append(f"Resolved YOLO model once for this job: {model_reference.uri} ({model_reference.etag}).")
    return logs


def _resolve_job_model(
    model_ref: str | None,
    sam_mode: SegmentationMode,
    view_family: ViewFamily = "auto",
) -> ModelReference | None:
    requested_ref = (model_ref or "").strip()
    app_settings = settings()
    # An explicit plan job resolves the plan family up front so it fails fast when
    # no plan checkpoint exists. ``auto`` starts with the elevation default;
    # localized views select and record their own detector family at run time.
    family = {"plan": "plan_v1", "elevation": "elevation_v2"}.get(view_family)
    if not requested_ref:
        if sam_mode not in VISION_MODES:
            return None
        if family != "plan_v1" and not (app_settings.yolo_remote_enabled or app_settings.runpod_model_catalog_enabled):
            return None
        if family == "plan_v1" and app_settings.yolo_plan_model_path is not None and not (
            app_settings.runpod_serverless_enabled or app_settings.runpod_model_catalog_enabled
        ):
            from ..model_catalog import catalog_entry, catalog_reference, verify_checkpoint
            entry = catalog_entry("auto_latest", "plan_v1")
            path = app_settings.yolo_plan_model_path
            if path.is_file() and path.name == entry["filename"]:
                verify_checkpoint(str(path), entry["sha256"], entry["size"])
                return catalog_reference(entry, "local")
            return None  # local plan weights are picked up by the worker from settings
        requested_ref = "auto_latest"
    try:
        return resolve_yolo_weight(app_settings, requested_ref, family)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Could not resolve YOLO model {requested_ref!r}: {exc}") from exc


async def _store_input_pdf(job_id: str, file: UploadFile | None, s3_key: str | None) -> str:
    if not file:
        return str(s3_key)

    pdf_key = f"jobs/{job_id}/input.pdf"
    storage().put_bytes(pdf_key, await file.read(), "application/pdf")
    return pdf_key
