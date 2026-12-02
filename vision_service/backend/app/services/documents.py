"""One PDF upload, durable page jobs, and a current drawing-set composition."""
from __future__ import annotations

import json
import asyncio
import re
import uuid
import threading
from copy import deepcopy
from typing import Any

import fitz
from fastapi import HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from ..dependencies import state, storage
from ..pipeline.document_composer import compose_document
from ..pipeline.classifier import refresh_saved_support
from ..pipeline.page_duplicates import VERSION as DUPLICATE_VERSION, find_duplicate_pages, annotate_duplicate_pages
from ..pipeline.document_context import extract_document_context, enrich_page_features, resolve_document_keynotes, LABEL_SELECTION, NATIVE_PDF_LOCK, open_source_pdf
from ..pipeline.drawing_evidence import EVIDENCE_VERSION, apply_drawing_evidence, extract_document_evidence
from ..state import utc_now
from .job_records import create_job_record, validate_create_job_request, _resolve_job_model
from .job_status import enrich_job_status
from ..pipeline.native_preparation import NATIVE_INPUT_SCHEMA, MAX_NATIVE_INPUT_BYTES, validate_native_preparation

MAX_PAGES = 200
_PREPARATION_LOCK = threading.Lock()


def _plan_checkpoint_available() -> bool:
    from ..dependencies import settings
    from ..model_catalog import model_catalog
    configured = settings()
    if configured.runpod_model_catalog_enabled:
        return bool(model_catalog().get("families", {}).get("plan_v1", {}).get("default"))
    if configured.runpod_serverless_enabled:
        return bool(configured.runpod_plan_model_key)
    return configured.yolo_plan_model_path is not None and configured.yolo_plan_model_path.is_file()


def _detector_families(page: dict[str, Any]) -> list[str]:
    return (page.get("view_routing") or {}).get("detector_families") or [page["view_family"]]


def page_job_ids(page: dict[str, Any]) -> list[str]:
    return [page["job_id"], *[job["job_id"] for job in page.get("supplemental_jobs") or []]]


def _aggregate_status(jobs: list[dict[str, Any]]) -> str:
    statuses = [job["status"] for job in jobs]
    settled = all(status in {"completed", "failed", "partial"} for status in statuses)
    if all(status == "completed" for status in statuses):
        return "completed"
    if settled:
        return "partial" if any(status in {"completed", "partial"} for status in statuses) else "failed"
    return "running" if any(status in {"running", "completed", "partial"} for status in statuses) else "queued"


def select_pages(selection: str, count: int) -> list[int]:
    if selection.strip().lower() in {"", "all"}:
        numbers = list(range(1, count + 1))
    else:
        numbers_set = set()
        for token in selection.split(","):
            match = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+))?\s*", token)
            if not match:
                raise HTTPException(400, "Pages must be 'all' or a list such as 1,3-5.")
            start, end = int(match[1]), int(match[2] or match[1])
            if start < 1 or end < start or end > count:
                raise HTTPException(400, f"Pages must be within 1..{count}.")
            numbers_set.update(range(start, end + 1))
        numbers = sorted(numbers_set)
    if not numbers or len(numbers) > MAX_PAGES:
        raise HTTPException(400, f"Choose between 1 and {MAX_PAGES} pages.")
    return numbers


async def create_document(file: UploadFile, pages: str, dpi: int, sam_mode: Any,
                          text_prompts: list[str], model_ref: str | None, view_family: Any,
                          elevation_model_ref: str | None = None, plan_model_ref: str | None = None) -> dict[str, Any]:
    validate_create_job_request(file, None, 1, dpi)
    pdf = await file.read()
    # Legacy synchronous clients retain their response, without blocking ASGI
    # health checks. The browser uses the durable queued preparation path below.
    return await run_in_threadpool(lambda: asyncio.run(_prepare_document(
        pdf, file.filename, pages, dpi, sam_mode, text_prompts, model_ref, view_family,
        elevation_model_ref, plan_model_ref)))


async def _prepare_document(pdf, filename, pages, dpi, sam_mode, text_prompts, model_ref, view_family,
                            elevation_model_ref=None, plan_model_ref=None, *, document_id=None,
                            existing_pdf_key=None, on_progress=None, native_preparation=None):
    try:
        with NATIVE_PDF_LOCK, open_source_pdf(pdf) as source:
            if source.needs_pass:
                raise HTTPException(400, "Unlock the PDF before uploading.")
            count = source.page_count
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(400, "Upload a readable PDF.") from exc
    numbers = select_pages(pages, count)
    if native_preparation is not None:
        # Validate every submitted page before selecting unique representatives.
        with NATIVE_PDF_LOCK, open_source_pdf(pdf) as source:
            validate_native_preparation(native_preparation, pdf, source, numbers)
    duplicate_index = find_duplicate_pages(pdf, numbers)
    # Only exact duplicates share inference. Markup variants retain independent
    # processing and original results, even though the sidebar groups the sheet.
    numbers = [number for group in duplicate_index["groups"]
               for number in (group["source_page_numbers"] if group["kind"] == "markup_variant"
                              else [group["canonical_page_number"]])]
    numbers.sort()
    if native_preparation is not None:
        native_preparation = {**native_preparation, "source_page_numbers": numbers,
                              "pages": [p for p in native_preparation["pages"] if p["page_number"] in numbers]}
    from ..dependencies import settings
    if on_progress:
        on_progress("Reading text anchors", numbers[0], 0, 2 * len(numbers))
    kwargs = {"settings": settings()}
    if on_progress:
        kwargs["on_progress"] = on_progress
    if native_preparation is not None:
        kwargs["native_preparation"] = native_preparation
    context = extract_document_context(pdf, numbers, **kwargs)
    if len(json.dumps(context).encode()) > 32_000_000:
        raise HTTPException(400, "Drawing-set labels exceed the context limit; select fewer pages.")
    # Each family has its own job-scoped selection. Legacy model_ref still
    # selects elevation in auto mode, or the explicitly requested family.
    selections = {"elevation": elevation_model_ref or (model_ref if view_family != "plan" else None),
                  "plan": plan_model_ref or (model_ref if view_family == "plan" else None)}
    references = {}
    auto_vision = view_family == "auto" and sam_mode in {"vision_yolo", "hybrid_vision_sam3"}
    needs_plan = auto_vision and any("plan" in _detector_families(page) for page in context["pages"])
    plan_available = needs_plan and _plan_checkpoint_available()
    if needs_plan and not plan_available:
        raise HTTPException(400, "Drawing set contains plan views but no plan_v1 checkpoint is available. Configure the plan model before inference.")
    if auto_vision:
        needed = {family for page in context["pages"] for family in _detector_families(page)}
        for family in sorted(needed & {"elevation", "plan"}):
            references[family] = _resolve_job_model(selections[family], sam_mode, family)
    else:
        references[view_family] = _resolve_job_model(selections.get(view_family, model_ref), sam_mode, view_family)
    document_id = document_id or uuid.uuid4().hex
    # Drawing-set artifacts are inference inputs/results, so use the same
    # jobs namespace already authorized for the API and geometry workers.
    prefix = f"jobs/documents/{document_id}"
    pdf_key, context_key = f"{prefix}/input.pdf", f"{prefix}/context.json"
    if not existing_pdf_key:
        storage().put_bytes(pdf_key, pdf, "application/pdf")
    else:
        pdf_key = existing_pdf_key
    storage().put_json(context_key, context)
    children = []
    for page in context["pages"]:
        families = _detector_families(page)
        mixed = auto_vision and {"plan", "elevation"}.issubset(families)
        primary_family = page["view_family"]
        requested_family = primary_family if auto_vision else view_family
        created = await create_job_record(None, pdf_key, page["page_number"], dpi, sam_mode, text_prompts, None,
                                          model_ref=selections.get(requested_family, model_ref), view_family=requested_family, document_id=document_id,
                                          document_context_key=context_key, model_reference_override=references.get(requested_family))
        # Dense local OCR/text belongs to inference context, not every status
        # response. Keep only sheet metadata and semantic labels in the manifest.
        child = {**{k:v for k,v in page.items() if k != "inference_texts"}, "job_id": created["job_id"], "supplemental_jobs": []}
        if mixed and plan_available:
            family = "plan" if primary_family == "elevation" else "elevation"
            supplemental = await create_job_record(None, pdf_key, page["page_number"], dpi, "vision_yolo", text_prompts, None,
                model_ref=selections[family], view_family=family, document_id=document_id,
                document_context_key=context_key, model_reference_override=references[family])
            child["supplemental_jobs"].append({"job_id": supplemental["job_id"], "view_family": family})
        children.append(child)
    manifest = {"document_id": document_id, "filename": filename, "pdf_page_count": count,
                "created_at": utc_now(), "context_key": context_key, "pages": children,
                "page_deduplication": duplicate_index,
                "native_input_schema": NATIVE_INPUT_SCHEMA if native_preparation is not None else None}
    storage().put_json(f"{prefix}/manifest.json", manifest)
    return get_document(document_id)


async def queue_document(file: UploadFile, pages, dpi, sam_mode, text_prompts, model_ref, view_family,
                         elevation_model_ref=None, plan_model_ref=None, *, native_preparation: UploadFile | None = None):
    """Stream upload to durable storage, acknowledge before PDF/AI work starts."""
    validate_create_job_request(file, None, 1, dpi)
    document_id = uuid.uuid4().hex
    prefix = f"jobs/documents/{document_id}"
    request = dict(pages=pages, dpi=dpi, sam_mode=sam_mode, text_prompts=text_prompts, model_ref=model_ref,
                   view_family=view_family, elevation_model_ref=elevation_model_ref, plan_model_ref=plan_model_ref)
    def persist():
        native_key = None
        if native_preparation is not None:
            raw = native_preparation.file.read(MAX_NATIVE_INPUT_BYTES + 1)
            if len(raw) > MAX_NATIVE_INPUT_BYTES:
                raise HTTPException(413, "Native preparation exceeds 32 MB.")
            try:
                prepared = json.loads(raw)
            except (ValueError, UnicodeError) as exc:
                raise HTTPException(400, "Native preparation must be JSON.") from exc
            if not isinstance(prepared, dict) or prepared.get("schema") != NATIVE_INPUT_SCHEMA:
                raise HTTPException(400, "Unsupported native preparation schema.")
            native_key = f"{prefix}/native-input.json"
            storage().put_json(native_key, prepared)
        file.file.seek(0)
        storage().put_file(f"{prefix}/input.pdf", file.file, "application/pdf")
        now = utc_now()
        state().put({"job_id": document_id, "status": "queued", "stage": "Queued for document preparation",
                     "progress": 0, "created_at": now, "updated_at": now, "artifacts": {}, "metrics": {},
                     "logs": ["PDF stored. Preparing text anchors and view regions in the worker queue."], "errors": [],
                     "config": {"operation": "prepare_document", "document_id": document_id,
                                "pdf_key": f"{prefix}/input.pdf", "filename": file.filename, "request": request,
                                "native_preparation_key": native_key}})
        storage().put_json(f"{prefix}/manifest.json", {"document_id": document_id, "filename": file.filename,
                            "created_at": now, "preparation_job_id": document_id, "pages": [], "pdf_page_count": 0,
                            "native_input_schema": NATIVE_INPUT_SCHEMA if native_key else None})
        return get_document(document_id)
    return await run_in_threadpool(persist)


def prepare_queued_document(document_id: str, work_queue) -> None:
    """A durable queue task; never holds the API request open while models start."""
    with _PREPARATION_LOCK:
        record = state().get(document_id)
        if not record or record["status"] in {"completed", "failed"}:
            return
        config = record["config"]
        def progress(stage, page, done, total):
            state().update(document_id, lambda r: r.update(status="running",
                stage=f"{stage} · page {page}", progress=min(95, round(done / max(1, total) * 95))))
        progress("Opening uploaded PDF", 1, 0, 1)
        # A restarted queue delivery can finish dispatching an already prepared
        # manifest without rerunning paid localization or creating duplicate jobs.
        manifest = get_manifest(document_id)
        if not manifest["pages"]:
            with storage().materialized_file(config["pdf_key"]) as source:
                prepared = storage().get_json(config["native_preparation_key"]) if config.get("native_preparation_key") else None
                asyncio.run(_prepare_document(source, config["filename"], **config["request"],
                    document_id=document_id, existing_pdf_key=config["pdf_key"], on_progress=progress,
                    native_preparation=prepared))
            manifest = get_manifest(document_id)
        for page in manifest["pages"]:
            for job_id in page_job_ids(page):
                work_queue.send({"job_id": job_id})
        state().update(document_id, lambda r: r.update(status="completed", stage="Document preparation complete", progress=100))


def get_manifest(document_id: str) -> dict[str, Any]:
    if not re.fullmatch(r"[a-f0-9]{32}", document_id):
        raise HTTPException(404, "Drawing set not found.")
    key = f"jobs/documents/{document_id}/manifest.json"
    if not storage().exists(key):
        from ..dependencies import settings
        # Preserve existing local uploads from the initial multipage release.
        # S3 deployments stay within the existing jobs permission boundary.
        legacy = f"documents/{document_id}/manifest.json"
        if settings().storage_backend == "local" and storage().exists(legacy):
            key = legacy
    if not storage().exists(key):
        raise HTTPException(404, "Drawing set not found.")
    return storage().get_json(key)


def _duplicate_index(manifest: dict, object_store=None) -> dict | None:
    if manifest.get("page_deduplication"):
        return manifest["page_deduplication"]
    # Backfill is an explicit, CPU-only operation, never a slow PDF download on
    # the status polling path. Source files, jobs and results remain unchanged.
    object_store = object_store or storage()
    key = f"jobs/documents/{manifest['document_id']}/{DUPLICATE_VERSION}.json"
    return object_store.get_json(key) if object_store.exists(key) else None


def index_document_duplicates(document_id: str, *, reviewed_markup_pairs=()) -> dict:
    manifest, object_store = get_manifest(document_id), storage()
    if not manifest["pages"]:
        raise HTTPException(409, "Document preparation is not complete yet.")
    existing = _duplicate_index(manifest, object_store)
    if existing:
        return existing
    first = state().get(manifest["pages"][0]["job_id"])
    with object_store.materialized_file(first["config"]["pdf_key"]) as source:
        index = find_duplicate_pages(source, [p["page_number"] for p in manifest["pages"]],
                                     reviewed_markup_pairs=reviewed_markup_pairs)
    object_store.put_json(f"jobs/documents/{document_id}/{DUPLICATE_VERSION}.json", index)
    return index


def get_document(document_id: str) -> dict[str, Any]:
    from ..dependencies import settings
    manifest = get_manifest(document_id)
    state_store = state()
    stale_seconds = settings().stale_job_seconds
    if not manifest["pages"] and manifest.get("preparation_job_id"):
        record = state_store.get(manifest["preparation_job_id"])
        if record is None:
            raise HTTPException(503, "Document preparation job is unavailable.")
        preparation = enrich_job_status(record, stale_seconds)
        return {**manifest, "status": "failed" if record["status"] == "failed" else "preparing",
                "progress": record.get("progress", 0), "preparation": preparation,
                "error": record.get("error") or next(iter(record.get("errors") or []), None)}
    records = state_store.get_many([job_id for page in manifest["pages"] for job_id in page_job_ids(page)])
    pages = []
    for page in manifest["pages"]:
        record = records.get(page["job_id"])
        if record is None:
            raise HTTPException(503, "A drawing-set page job is unavailable.")
        job = enrich_job_status(record, stale_seconds)
        supplemental = []
        for item in page.get("supplemental_jobs") or []:
            extra = records.get(item["job_id"])
            if extra is None:
                raise HTTPException(503, "A supplemental drawing-set job is unavailable.")
            supplemental.append({**item, "job": enrich_job_status(extra, stale_seconds)})
        jobs = [job, *[item["job"] for item in supplemental]]
        recovered = job.get("metrics", {}).get("page_context") or {}
        pages.append({**{k: v for k, v in page.items() if k != "labels"},
                      **{k: v for k, v in recovered.items() if k not in {"labels", "page_number"}},
                      "job": job, "supplemental_jobs": supplemental, "status": _aggregate_status(jobs),
                      "progress": round(sum(item.get("progress", 0) for item in jobs) / len(jobs))})
    status = _aggregate_status(pages)
    duplicate_index = _duplicate_index(manifest)
    annotate_duplicate_pages(pages, duplicate_index)
    return {"document_id": document_id, "filename": manifest["filename"], "pdf_page_count": manifest["pdf_page_count"],
            "native_input_schema": manifest.get("native_input_schema"),
            "page_deduplication": duplicate_index,
            "status": status, "progress": round(sum(page["progress"] for page in pages) / len(pages)),
            "pages": pages}


def _drawing_evidence(document_id: str, manifest: dict, object_store) -> dict | None:
    """Native grid, callout and dimension evidence, extracted once per evidence version.

    Existing uploads gain it on their next composition without repeating
    inference. Any extraction failure leaves composition on its prior evidence.
    """
    from ..dependencies import settings
    if not settings().drawing_evidence_enabled or not manifest["pages"]:
        return None
    key = f"jobs/documents/{document_id}/drawing-evidence-{EVIDENCE_VERSION}.json"
    if object_store.exists(key):
        return object_store.get_json(key)
    try:
        first = state().get(manifest["pages"][0]["job_id"])
        with object_store.materialized_file(first["config"]["pdf_key"]) as source:
            evidence = extract_document_evidence(source, [page["page_number"] for page in manifest["pages"]])
    except Exception:
        return None
    object_store.put_json(key, evidence)
    return evidence


def document_result(document_id: str) -> dict[str, Any]:
    manifest = get_manifest(document_id)
    object_store = storage()
    if not manifest["pages"]:
        raise HTTPException(409, "Document preparation is not complete yet.")
    document = get_document(document_id)
    originals = manifest["pages"]
    if any(page.get("label_selection") != LABEL_SELECTION for page in originals):
        # Old uploads can use improved native metadata without repeating vision
        # inference or rewriting their source features and job histories.
        cache_key = f"jobs/documents/{document_id}/native-context-{LABEL_SELECTION}.json"
        if not object_store.exists(cache_key):
            first = state().get(originals[0]["job_id"])
            with object_store.materialized_file(first["config"]["pdf_key"]) as source:
                native = extract_document_context(source, [page["page_number"] for page in originals])
            object_store.put_json(cache_key, native)
        refreshed = {page["page_number"]: page for page in object_store.get_json(cache_key)["pages"]}
        originals = [{**page, **refreshed[page["page_number"]]} for page in originals]
    pages = []
    for original, item in zip(originals, document["pages"], strict=True):
        job = item["job"]
        recovered = job.get("metrics", {}).get("page_context") or {}
        page = {**original, **recovered, "page_number": original["page_number"], "status": item["status"], "features": []}
        page.update({key: item[key] for key in ("source_page_numbers", "duplicate_canonical_page", "duplicate_of_page", "duplicate_kind") if key in item})
        # Keep the full-set preprocessed labels when the GPU confirms native
        # text. Scanned pages instead use the GPU's spatial Luna recovery.
        if (recovered.get("text_preprocessing") or {}).get("native_text_readable") is not False:
            page["labels"] = original.get("labels") or recovered.get("labels") or []
            page["label_selection"] = original.get("label_selection")
        jobs = [(job, None), *[(extra["job"], extra["view_family"]) for extra in item.get("supplemental_jobs") or []]]
        tags = list(page.get("keynote_tags") or [])
        for source_job, family in jobs:
            key = source_job.get("artifacts", {}).get("result")
            if source_job["status"] != "completed" or not key or not object_store.exists(key):
                continue
            for source_feature in object_store.get_json(key).get("features") or []:
                feature = deepcopy(source_feature)
                # Legacy corrections predate per-feature provenance. Preserve
                # every feature in such a job rather than second-guessing an edit.
                if "Manual corrections saved." not in (source_job.get("logs") or []):
                    refresh_saved_support(feature)
                source_id = str(feature["id"])
                feature["id"] = f"{family}:{source_id}" if family else source_id
                props = feature.setdefault("properties", {})
                props.update(source_job_id=source_job["job_id"], source_feature_id=source_id)
                source_family = (source_job.get("metrics", {}).get("view_family")
                                 or source_job.get("config", {}).get("view_family"))
                if source_family in {"plan", "elevation"}:
                    props.setdefault("diagnostics", {}).setdefault("view_family", source_family)
                if family:
                    props.setdefault("diagnostics", {})["view_family"] = family
                page["features"].append(feature)
            if family:
                tags.extend((source_job.get("metrics", {}).get("page_context") or {}).get("keynote_tags") or [])
        page["keynote_tags"] = tags
        pages.append(page)
    resolve_document_keynotes(pages)
    for page in pages:
        enrich_page_features(page)
    evidence_summary = apply_drawing_evidence(pages, _drawing_evidence(document_id, manifest, object_store))
    result = compose_document(pages, document_id=document_id)
    result["drawing_evidence"] = evidence_summary
    result["page_deduplication"] = document.get("page_deduplication")
    result["status"] = document["status"]
    result["context_complete"] = document["status"] == "completed"
    if not result["context_complete"]:
        for page in result["pages"]:
            for feature in page["features"]:
                props = feature["properties"]
                props["needs_review"] = True
                diagnostics = props.setdefault("diagnostics", {})
                diagnostics["needs_review"] = True
                diagnostics.setdefault("review_reasons", []).append("document_context_incomplete")
        for system in result.get("canopy_systems") or []:
            system["needs_review"] = True
    return result


def correct_document_page(document_id: str, page_number: int, request: Any) -> dict[str, Any]:
    from collections import defaultdict
    from ..models import CorrectionRequest
    from .corrections import apply_manual_corrections
    page = next((page for page in document_result(document_id)["pages"] if page["page_number"] == page_number), None)
    if page is None:
        raise HTTPException(404, "Drawing-set page not found.")
    features = {str(feature["id"]): feature for feature in page["features"]}
    allowed = set(page_job_ids(page))
    grouped = defaultdict(list)
    for correction in request.corrections:
        feature = features.get(correction.feature_id)
        if feature is None:
            raise HTTPException(400, "Correction refers to an unavailable page feature.")
        props = feature["properties"]
        if props["source_job_id"] not in allowed:
            raise HTTPException(400, "Correction source does not belong to this page.")
        grouped[props["source_job_id"]].append(correction.model_copy(update={"feature_id": props["source_feature_id"]}))
    # Resolve every requested feature before writing any source artifact.
    for job_id, corrections in grouped.items():
        apply_manual_corrections(job_id, CorrectionRequest(corrections=corrections, note=request.note))
    return {"document_id": document_id, "page_number": page_number, "corrected_jobs": list(grouped)}
