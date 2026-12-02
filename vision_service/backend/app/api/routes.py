from __future__ import annotations

import secrets
from typing import Any

from fastapi import APIRouter, BackgroundTasks, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse, Response

from ..dependencies import queue, settings, state, storage
from ..model_weights import list_yolo_weights, refresh_yolo_weights, resolve_yolo_weight, select_yolo_weight
from ..models import (
    CorrectionRequest,
    DocumentComposeRequest,
    ExemplarCoordinateSpace,
    ModelWeightSelectionRequest,
    SegmentationMode,
    ViewFamily,
)
from ..pipeline.document_composer import compose_document
from ..pipeline.runner import run_pipeline_job
from ..services.corrections import apply_manual_corrections
from ..services.job_records import create_job_record, validate_create_job_request
from ..services.job_status import enrich_job_status, mark_job_for_retry
from ..services.documents import create_document, get_document, get_manifest, document_result, page_job_ids, correct_document_page
from ..pipeline.classifier import refresh_saved_support
from .artifacts import stream_artifact
from .parsing import parse_exemplars, parse_prompts
from ..services.documents import queue_document, prepare_queued_document
from ..pipeline.native_preparation import NATIVE_INPUT_SCHEMA

router = APIRouter()


@router.get("/health")
def health() -> dict[str, Any]:
    return {"ok": True, "service": "canopy-detector-api", "native_input_schema": NATIVE_INPUT_SCHEMA}


@router.get("/model-weights")
def get_model_weights() -> dict[str, Any]:
    try:
        configured = settings()
        return {**list_yolo_weights(configured), "workflow": {
            "view_localization_enabled": configured.view_localization_enabled,
            "view_localization_model": configured.view_localization_model,
            "text_fallback_enabled": configured.text_fallback_enabled,
            "text_fallback_model": configured.text_fallback_model,
        }}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/model-weights/resolve")
def resolve_model_weights(ref: str = Query(default="auto_latest")) -> dict[str, Any]:
    try:
        return resolve_yolo_weight(settings(), ref).model_dump(mode="json", exclude_none=True)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/model-weights/select")
def select_model_weights(
    request: ModelWeightSelectionRequest,
    admin_token: str | None = Header(default=None, alias="X-Canopy-Admin-Token"),
) -> dict[str, Any]:
    _require_model_admin(admin_token)
    try:
        result = select_yolo_weight(settings(), request.mode, request.key)
        # Apply the selection to this service's local weights right away
        # instead of waiting for the next TTL refresh before a job.
        result["refresh_notes"] = refresh_yolo_weights(settings(), force=True)
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _require_model_admin(provided_token: str | None) -> None:
    configured_token = settings().model_admin_token
    if not configured_token:
        raise HTTPException(status_code=503, detail="Global model selection is disabled.")
    if not provided_token or not secrets.compare_digest(provided_token, configured_token):
        raise HTTPException(status_code=403, detail="Invalid model administration token.")


@router.post("/jobs")
async def create_job(
    background_tasks: BackgroundTasks,
    file: UploadFile | None = File(default=None),
    exemplar_pdf: UploadFile | None = File(default=None),
    exemplar_geojson: UploadFile | None = File(default=None),
    s3_key: str | None = Form(default=None),
    page_number: int = Form(default=1),
    dpi: int = Form(default=200),
    sam_mode: SegmentationMode = Form(default="geometry_only"),
    text_prompts: str | None = Form(default=None),
    exemplar_metadata: str | None = Form(default=None),
    exemplar_page_number: int = Form(default=1),
    exemplar_coordinate_space: ExemplarCoordinateSpace = Form(default="image_px"),
    model_ref: str | None = Form(default=None),
    view_family: ViewFamily = Form(default="auto"),
) -> dict[str, Any]:
    validate_create_job_request(file, s3_key, page_number, dpi)
    response = await create_job_record(
        file=file,
        s3_key=s3_key,
        page_number=page_number,
        dpi=dpi,
        sam_mode=sam_mode,
        text_prompts=parse_prompts(text_prompts, settings().default_prompts),
        exemplar_metadata=parse_exemplars(exemplar_metadata),
        exemplar_pdf=exemplar_pdf,
        exemplar_geojson=exemplar_geojson,
        exemplar_page_number=exemplar_page_number,
        exemplar_coordinate_space=exemplar_coordinate_space,
        model_ref=model_ref,
        view_family=view_family,
    )
    _dispatch_job(response["job_id"], background_tasks)
    return response


@router.post("/documents/compose")
def compose_document_results(request: DocumentComposeRequest) -> dict[str, Any]:
    """Join per-page results across one drawing set.

    Stateless: the caller supplies each page's GeoJSON features plus the sheet
    metadata it already holds (sheet code, faces, level). Unresolved plan
    projection candidates become canopies only with elevation/section corroboration.
    """

    if not request.pages:
        raise HTTPException(status_code=400, detail="At least one page is required.")
    return compose_document(
        [page.model_dump(mode="json") for page in request.pages],
        document_id=request.document_id,
    )


@router.post("/documents")
async def upload_document(background_tasks: BackgroundTasks, file: UploadFile = File(),
                          pages: str = Form(default="all"), dpi: int = Form(default=200),
                          sam_mode: SegmentationMode = Form(default="vision_yolo"),
                          text_prompts: str | None = Form(default=None), model_ref: str | None = Form(default=None),
                          view_family: ViewFamily = Form(default="auto"),
                          elevation_model_ref: str | None = Form(default=None),
                          plan_model_ref: str | None = Form(default=None),
                          native_preparation: UploadFile | None = File(default=None),
                          defer_preparation: bool = Form(default=False)) -> dict[str, Any]:
    if defer_preparation:
        document = await queue_document(file, pages, dpi, sam_mode, parse_prompts(text_prompts, settings().default_prompts),
                                        model_ref, view_family, elevation_model_ref, plan_model_ref,
                                        native_preparation=native_preparation)
        _dispatch_preparation(document["document_id"], background_tasks)
        return JSONResponse(document, status_code=202)
    if native_preparation is not None:
        raise HTTPException(400, "Native preparation requires defer_preparation=true.")
    document = await create_document(file, pages, dpi, sam_mode, parse_prompts(text_prompts, settings().default_prompts),
                                     model_ref, view_family, elevation_model_ref, plan_model_ref)
    for page in document["pages"]:
        for job_id in page_job_ids(page):
            _dispatch_job(job_id, background_tasks)
    return document


@router.post("/documents/{document_id}/retry")
def retry_document_preparation(document_id: str, background_tasks: BackgroundTasks):
    document = get_document(document_id)
    preparation = document.get("preparation")
    if not preparation or preparation["status"] != "failed":
        raise HTTPException(409, "No failed document preparation needs retrying.")
    mark_job_for_retry(preparation["job_id"], state())
    _dispatch_preparation(preparation["job_id"], background_tasks)
    return get_document(document_id)


@router.get("/documents/{document_id}")
def document_status(document_id: str) -> dict[str, Any]:
    return get_document(document_id)


@router.get("/documents/{document_id}/result")
def composed_document_result(document_id: str) -> dict[str, Any]:
    return document_result(document_id)


@router.post("/documents/{document_id}/pages/{page_number}/correct")
def correct_drawing_set_page(document_id: str, page_number: int, request: CorrectionRequest) -> dict[str, Any]:
    return correct_document_page(document_id, page_number, request)


@router.post("/documents/{document_id}/pages/{page_number}/retry")
def retry_drawing_set_page(document_id: str, page_number: int, background_tasks: BackgroundTasks) -> dict[str, Any]:
    page = next((page for page in get_document(document_id)["pages"] if page["page_number"] == page_number), None)
    if page is None:
        raise HTTPException(404, "Drawing-set page not found.")
    jobs = [page["job"], *[extra["job"] for extra in page.get("supplemental_jobs") or []]]
    eligible = [job for job in jobs if job["status"] == "failed"]
    if not eligible:
        raise HTTPException(409, "No failed page pass needs retrying.")
    for job in eligible:
        record = mark_job_for_retry(job["job_id"], state())
        _dispatch_job(record["job_id"], background_tasks)
    return get_document(document_id)


@router.get("/documents/{document_id}/pages/{page_number}/overlay")
def document_overlay(document_id: str, page_number: int) -> Response:
    from ..pipeline.overlay import render_overlay
    pages = document_result(document_id)["pages"]
    page = next((page for page in pages if page["page_number"] == page_number), None)
    if not page:
        raise HTTPException(404, "Page overlay not available yet.")
    jobs = [_get_record(job_id) for job_id in page_job_ids(page)]
    job = next((job for job in jobs if job["status"] == "completed" and job.get("artifacts", {}).get("page_render")
                and storage().exists(job["artifacts"]["page_render"])), None)
    if job is None:
        raise HTTPException(404, "Page overlay not available yet.")
    detections = [{"id": feature["id"], "class": feature["properties"]["class"],
                   "polygon_pdf": feature["geometry"]["coordinates"][0]} for feature in page["features"]]
    return Response(render_overlay(storage().get_bytes(job["artifacts"]["page_render"]), detections,
                                   job["config"]["dpi"]), media_type="image/png")


def _drawing_preview(record: dict[str, Any], page_number: int) -> Response:
    from ..services.page_preview import source_page_svg
    key = f"jobs/{record['job_id']}/page-preview-v1-{page_number}.svg"
    if not storage().exists(key):
        with storage().materialized_file(record["config"]["pdf_key"]) as source:
            data = source_page_svg(source, page_number)
        storage().put_bytes(key, data, "image/svg+xml")
    return Response(storage().get_bytes(key), media_type="image/svg+xml",
                    headers={"Cache-Control": "private, max-age=86400, immutable", "X-Content-Type-Options": "nosniff"})


@router.get("/documents/{document_id}/pages/{page_number}/drawing.svg")
def document_drawing(document_id: str, page_number: int) -> Response:
    manifest = get_manifest(document_id)
    page = next((p for p in manifest["pages"] if p["page_number"] == page_number), None)
    if page is None:
        group = next((g for g in (manifest.get("page_deduplication") or {}).get("groups", [])
                      if page_number in g["source_page_numbers"]), None)
        if group:
            page = next((p for p in manifest["pages"] if p["page_number"] == group["canonical_page_number"]), None)
    if page is None:
        raise HTTPException(404, "Drawing-set page not found.")
    return _drawing_preview(_get_record(page["job_id"]), page_number)


@router.get("/jobs/{job_id}/drawing.svg")
def job_drawing(job_id: str) -> Response:
    record = _get_record(job_id)
    return _drawing_preview(record, record["config"]["page_number"])


@router.get("/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    return enrich_job_status(_get_record(job_id), settings().stale_job_seconds)


@router.post("/jobs/{job_id}/retry")
def retry_job(job_id: str, background_tasks: BackgroundTasks) -> dict[str, Any]:
    record = mark_job_for_retry(job_id, state())
    _dispatch_job(job_id, background_tasks)
    return enrich_job_status(record, settings().stale_job_seconds)


@router.get("/jobs/{job_id}/result")
def get_result(job_id: str) -> JSONResponse:
    record = _get_record(job_id)
    key = record.get("artifacts", {}).get("result")
    if not key or not storage().exists(key):
        raise HTTPException(status_code=404, detail="Result not available yet.")
    result = storage().get_json(key)
    if "Manual corrections saved." not in (record.get("logs") or []):
        for feature in result.get("features") or []:
            refresh_saved_support(feature)
    return JSONResponse(result)


@router.get("/jobs/{job_id}/overlay")
def get_overlay(job_id: str):
    record = _get_record(job_id)
    key = record.get("artifacts", {}).get("overlay")
    if not key or not storage().exists(key):
        raise HTTPException(status_code=404, detail="Overlay not available yet.")
    return stream_artifact(key, "image/png")


@router.get("/jobs/{job_id}/artifacts")
def get_artifacts(job_id: str) -> dict[str, Any]:
    record = _get_record(job_id)
    keys = storage().list_prefix(f"jobs/{job_id}/")
    return {"job_id": job_id, "artifacts": record.get("artifacts", {}), "keys": keys}


@router.post("/jobs/{job_id}/correct")
def correct_job(job_id: str, request: CorrectionRequest) -> dict[str, Any]:
    return apply_manual_corrections(job_id, request)


def _dispatch_preparation(document_id: str, background_tasks: BackgroundTasks) -> None:
    if settings().run_inline:
        # The embedded GPU API has no queue consumer. A sync background task
        # keeps preparation off the event loop and acknowledges the upload first.
        background_tasks.add_task(_prepare_inline_document, document_id)
        return
    queue().send({"job_id": document_id, "operation": "prepare_document"})


def _prepare_inline_document(document_id: str) -> None:
    from types import SimpleNamespace

    children: list[dict[str, Any]] = []
    try:
        prepare_queued_document(document_id, SimpleNamespace(send=children.append))
    except Exception as error:
        state().update(document_id, lambda record: record.update(
            status="failed", stage="failed", error=str(error)))
        return
    for child in children:
        try:
            run_pipeline_job(child["job_id"], settings(), storage(), state())
        except Exception as error:
            state().update(child["job_id"], lambda record: record.update(
                status="failed", stage="failed", error=str(error)))


def _dispatch_job(job_id: str, background_tasks: BackgroundTasks) -> None:
    if settings().run_inline:
        background_tasks.add_task(run_pipeline_job, job_id, settings(), storage(), state())
        return
    queue().send({"job_id": job_id})


def _get_record(job_id: str) -> dict[str, Any]:
    record = state().get(job_id)
    if not record:
        raise HTTPException(status_code=404, detail="Job not found.")
    return record
