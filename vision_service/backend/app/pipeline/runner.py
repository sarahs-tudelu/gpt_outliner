from __future__ import annotations

import time
import threading
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image

from ..config import Settings
from ..model_weights import materialize_yolo_weight, refresh_yolo_weights
from ..models import JobConfig, ModelReference, calibrated_render_dpi
from ..state import StateStore, utc_now
from ..storage import ObjectStorage
from .assemblies import assemble_canopy_parts, is_canopy_part_class
from .candidates import generate_raster_candidates, generate_vector_candidates, merge_candidates
from .classifier import classify_support
from .coordinates import bbox_from_polygon, pdf_to_px_bbox
from .geojson import detections_to_geojson
from .masks import encode_mask_png
from .overlay import render_overlay
from .pdf_extract import render_and_extract
from .plan_projections import (
    PLAN_CLASSIFICATION_VERSION,
    assemble_plan_projections,
    classify_plan_projection,
    is_plan_part_class,
)
from .system_context import CLASSIFICATION_VERSION, add_system_context, prepare_classification_context
from .sam3 import refine_candidates_with_sam, run_sam3_segmentation
from .view_routing import classify_view_family
from .drawing_views import DRAWING_VIEW_POLICY
from .view_localization import routed_family
from .yolo import run_yolo_segmentation, cuda_model_metrics
from .vector_geometry import refine_vector_candidates
from .vector_callouts import bind_vector_callouts

GPU_PIPELINE_LOCK = threading.RLock()

MAX_HYBRID_SAM_BOX_PROMPTS = 16
SAM_MODES = {"sam3_text", "sam3_exemplar", "hybrid_vector_sam3", "hybrid_vision_sam3"}
YOLO_MODES = {"vision_yolo", "hybrid_vision_sam3"}
DETECTION_CLASS = "canopy"
PLAN_FAMILY = "plan_v1"


def run_routed_yolo_parts(image, bundle, settings, reference=None, model_path_override=None, requested="auto"):
    """Choose weights per family and retain the identity actually used for every part."""
    from ..model_catalog import catalog_entry, catalog_reference, verify_checkpoint
    if not settings.yolo_enabled:
        return [], ["YOLO vision model disabled."], {"detector_models": []}
    routing = routed_family(bundle, requested, settings.view_family_default)
    if (bundle.get("view_localization") or {}).get("status") == "failed":
        raise RuntimeError("Drawing view routing requires review: " + bundle["view_localization"]["error"])
    candidates, logs, metrics = [], [], {"detector_models": []}
    if not routing["detector_families"]:
        metrics.update(yolo_execution_skipped=True, yolo_skip_reason="no_routed_drawings",
                       view_localization=bundle.get("view_localization"))
        if settings.yolo_require_cuda:
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("The extraction worker must have a CUDA GPU")
            device = torch.cuda.current_device()
            metrics.update(gpu_runtime_device=f"cuda:{device}", gpu_runtime_gpu_name=torch.cuda.get_device_name(device))
    for family in routing["detector_families"]:
        plan = family == "plan"
        expected = PLAN_FAMILY if plan else "elevation_v2"
        selected, path = reference, model_path_override
        if _model_family(selected, path, settings) != expected:
            selected, path = None, None
        if selected is None and settings.runpod_model_catalog_enabled:
            entry = catalog_entry("auto_latest", expected)
            selected = catalog_reference(entry, str(settings.runpod_endpoint_id or "local"))
            path = settings.yolo_model_path.parent / entry["filename"]
            verify_checkpoint(str(path), entry["sha256"], entry["size"])
        elif path is None and selected is not None:
            path = materialize_yolo_weight(settings, selected)
        elif path is None:
            path = settings.yolo_plan_model_path if plan else settings.yolo_model_path
            if not plan:
                logs.extend(refresh_yolo_weights(settings))
            if path is None or not Path(path).exists():
                raise RuntimeError(f"No {expected} checkpoint available for a routed {family} view")
            # Apply the exact calibration to the locally installed plan artifact.
            if plan:
                entry = catalog_entry("auto_latest", PLAN_FAMILY)
                if Path(path).name == entry["filename"]:
                    verify_checkpoint(str(path), entry["sha256"], entry["size"])
                    selected = catalog_reference(entry, "local")
        family_bundle = {**bundle, "view_family": family}
        configured = _yolo_settings_for_job(settings, selected, plan_page=plan)
        # Runtime regions and anchored tiles apply to both model families.
        configured = configured.model_copy(update={"yolo_view_policy": DRAWING_VIEW_POLICY})
        parts, messages = run_yolo_segmentation(image, family_bundle, configured, model_path=Path(path))
        proof = selected.model_dump(mode="json", exclude_none=True) if selected else {"family": expected, "path": str(path)}
        for part in parts:
            part["view_family"] = family
            part["model_requires_review"] = bool(selected and selected.requires_review)
            part["detector_model"] = proof
        if selected and selected.requires_review:
            logs.append(f"{family}: checkpoint validation targets not met; all proposals require review.")
        candidates.extend(parts)
        logs.extend(f"{family}: {message}" for message in messages)
        metrics["detector_models"].append(proof)
        if settings.yolo_require_cuda:
            metrics.update(cuda_model_metrics(Path(path)))
    return candidates, logs, metrics


def _region_bundle(bundle, family, region_id=None):
    result = {**bundle, "view_family": family}
    result.pop("classification_context", None)
    region = next((r for r in bundle.get("view_regions", []) if r["id"] == region_id), None)
    if region:
        x0, y0, x1, y1 = region["bbox_pdf"]
        result["region_bbox_pdf"] = region["bbox_pdf"]
        def inside(box):
            return x0 <= (box[0] + box[2]) / 2 <= x1 and y0 <= (box[1] + box[3]) / 2 <= y1
        result["texts"] = [row for row in bundle.get("texts", []) if inside(row["bbox"])]
        result["lines"] = [row for row in bundle.get("lines", [])
                           if inside([row["x1"], row["y1"], row["x2"], row["y2"]])]
        # Keep sheet/drawing-set definitions, but no neighbouring spatial anchors.
        local_definitions = (bundle.get("classification_context") or {}).get("definitions", {})
        prepare_classification_context(result)
        for tag, definitions in local_definitions.items():
            result["classification_context"]["definitions"].setdefault(tag, definitions)
    else:
        prepare_classification_context(result)
    return result


def assemble_routed_parts(parts, bundle):
    assemblies, logs = [], []
    groups = {(part.get("view_family", bundle["view_family"]), part.get("view_region_id")) for part in parts}
    for family, region_id in sorted(groups, key=str):
        group = [part for part in parts if (part.get("view_family", bundle["view_family"]), part.get("view_region_id")) == (family, region_id)]
        context = _region_bundle(bundle, family, region_id)
        assembler = assemble_plan_projections if family == "plan" else assemble_canopy_parts
        proposals, messages = assembler(group, context)
        for proposal in proposals:
            proposal.update(view_family=family, view_region_id=region_id)
            proposal["model_requires_review"] = any(p.get("model_requires_review") for p in group)
            proposal["detector_model"] = group[0].get("detector_model")
        assemblies.extend(proposals)
        logs.extend(messages)
    return assemblies, logs


def _plan_yolo_settings(settings: Settings) -> Settings:
    """Class thresholds for the plan detector; the elevation profile never applies."""

    return settings.model_copy(
        update={"yolo_class_confidence": dict(settings.yolo_plan_class_confidence), "yolo_class_page_nms": {},
                "yolo_view_policy": DRAWING_VIEW_POLICY, "yolo_imgsz": 2560, "yolo_tile_imgsz": 2560,
                "yolo_tile_batch": 2, "yolo_iou": .7, "yolo_max_det": 500}
    )


def _model_family(reference: ModelReference | None, model_path: Path | None, settings: Settings) -> str:
    """Family of the checkpoint a job would run; unknown identities are elevation."""

    if reference and reference.family:
        return str(reference.family)
    if model_path is not None and settings.yolo_plan_model_path is not None:
        try:
            if model_path.resolve() == Path(settings.yolo_plan_model_path).resolve():
                return PLAN_FAMILY
        except OSError:
            pass
    return "elevation_v2"


def _yolo_settings_for_job(settings: Settings, reference: ModelReference | None, *, plan_page: bool = False) -> Settings:
    # Family defaults precede immutable checkpoint calibration in both workers.
    if plan_page:
        settings = _plan_yolo_settings(settings)
    profile = reference.inference if reference else None
    if not profile:
        return settings

    updates: dict[str, Any] = {}
    if profile.confidence is not None:
        updates["yolo_confidence"] = profile.confidence
    if profile.class_confidence:
        updates["yolo_class_confidence"] = {
            **settings.yolo_class_confidence,
            **profile.class_confidence,
        }
    if profile.iou is not None:
        updates["yolo_iou"] = profile.iou
    if profile.tile_merge_iou is not None:
        updates["yolo_tile_merge_iou"] = profile.tile_merge_iou
    for field in ("tile_merge_ios", "end2end", "imgsz", "tile_imgsz", "max_det", "view_policy", "tile_batch"):
        value = getattr(profile, field)
        if value is not None:
            updates[f"yolo_{field}"] = value
    if profile.class_page_nms:
        updates["yolo_class_page_nms"] = profile.class_page_nms
    return settings.model_copy(update=updates)


def _log(state: StateStore, job_id: str, message: str) -> None:
    def mutate(record: dict[str, Any]) -> None:
        record.setdefault("logs", []).append(message)

    state.update(job_id, mutate)


def _warn(state: StateStore, job_id: str, message: str) -> None:
    def mutate(record: dict[str, Any]) -> None:
        warnings = record.setdefault("operational_warnings", [])
        if message not in warnings:
            warnings.append(message)

    state.update(job_id, mutate)


def _stage(state: StateStore, job_id: str, stage: str, progress: int) -> None:
    def mutate(record: dict[str, Any]) -> None:
        record["status"] = "running"
        record["stage"] = stage
        record["progress"] = progress

    state.update(job_id, mutate)


def _artifact_key(job_id: str, name: str) -> str:
    return f"jobs/{job_id}/{name}"


def _normalize_candidate_ids(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for idx, candidate in enumerate(candidates, start=1):
        candidate["id"] = f"det-{idx:03d}"
        candidate["bbox_pdf"] = candidate.get("bbox_pdf") or bbox_from_polygon(candidate["polygon_pdf"])
        candidate["bbox_px"] = candidate.get("bbox_px") or pdf_to_px_bbox(
            candidate["bbox_pdf"], int(candidate.get("dpi", 200))
        )
    return candidates


def _hybrid_sam_box_prompts(vector_candidates: list[dict[str, Any]], bundle: dict[str, Any]) -> list[list[float]]:
    image_width = float(bundle.get("image_width") or 0)
    image_height = float(bundle.get("image_height") or 0)
    boxes: list[list[float]] = []
    candidates = sorted(
        vector_candidates,
        key=lambda candidate: (candidate.get("score", 0), candidate.get("vector_geometry_score", 0)),
        reverse=True,
    )
    for candidate in candidates:
        bbox = candidate.get("bbox_px")
        if not bbox:
            continue
        boxes.append(_expand_bbox_px([float(value) for value in bbox], image_width, image_height))
        if len(boxes) >= MAX_HYBRID_SAM_BOX_PROMPTS:
            break
    return boxes


def _candidate_box_prompts(candidates: list[dict[str, Any]], bundle: dict[str, Any]) -> list[list[float]]:
    image_width = float(bundle.get("image_width") or 0)
    image_height = float(bundle.get("image_height") or 0)
    boxes: list[list[float]] = []
    for candidate in sorted(candidates, key=lambda item: item.get("score", 0), reverse=True):
        bbox = candidate.get("bbox_px")
        if not bbox:
            continue
        boxes.append(_expand_bbox_px([float(value) for value in bbox], image_width, image_height, pad_fraction=0.08))
        if len(boxes) >= MAX_HYBRID_SAM_BOX_PROMPTS:
            break
    return boxes


def _expand_bbox_px(
    bbox: list[float],
    image_width: float,
    image_height: float,
    min_side_px: float = 32.0,
    pad_fraction: float = 0.15,
) -> list[float]:
    x0, y0, x1, y1 = bbox
    width = max(0.0, x1 - x0)
    height = max(0.0, y1 - y0)
    pad_x = max(width * pad_fraction, (min_side_px - width) / 2.0, 0.0)
    pad_y = max(height * pad_fraction, (min_side_px - height) / 2.0, 0.0)
    return [
        max(0.0, x0 - pad_x),
        max(0.0, y0 - pad_y),
        min(image_width, x1 + pad_x) if image_width else x1 + pad_x,
        min(image_height, y1 + pad_y) if image_height else y1 + pad_y,
    ]


def _sam_failure_log(messages: list[str]) -> str | None:
    failure_terms = ("disabled", "unavailable", "failed", "no hugging face token", "requires cuda")
    for message in messages:
        lowered = message.lower()
        if any(term in lowered for term in failure_terms):
            return message
    return None


def _classified_detection(candidate: dict[str, Any], bundle: dict[str, Any]) -> dict[str, Any]:
    if candidate.get("source") == "plan_projection":
        return _classified_plan_detection(candidate, bundle)
    support_label, confidence, diagnostics = classify_support(candidate, bundle)
    diagnostics["support_inference_label"] = support_label
    if candidate.get("vector_refinement"):
        diagnostics["vector_refinement"] = candidate["vector_refinement"]
    diagnostics["view_family"] = str(bundle.get("view_family") or "elevation")
    if bundle.get("text_preprocessing"):
        diagnostics["text_preprocessing"] = bundle["text_preprocessing"]
        if bundle["text_preprocessing"]["status"] in {"failed", "unavailable", "disabled"}:
            diagnostics["needs_review"] = True
    assembly_diagnostics = candidate.get("assembly_diagnostics")
    if isinstance(assembly_diagnostics, dict):
        # Preserve the part boxes used to construct a YOLO assembly. Downstream
        # review/training consumers need these instead of one coarse canopy box.
        diagnostics.update(assembly_diagnostics)
    vision_class = str(candidate.get("vision_class") or "")
    if candidate.get("source") == "yolo":
        confidence_source = candidate.get("yolo_score")
        confidence = round(float(confidence_source or candidate.get("score") or confidence), 3)
        diagnostics["candidate_source"] = candidate.get("source")
        diagnostics["yolo_score"] = round(float(candidate.get("yolo_score") or 0.0), 3)
        diagnostics["needs_review"] = bool(diagnostics["needs_review"] or candidate.get("needs_review") or confidence < 0.55)
    else:
        confidence = round(float(candidate.get("score") or confidence), 3)
        diagnostics["needs_review"] = bool(diagnostics["needs_review"] or candidate.get("needs_review"))
    return {
        **candidate,
        "class": DETECTION_CLASS,
        "vision_class": vision_class or DETECTION_CLASS,
        "confidence": confidence,
        "system_type": diagnostics["system_type"],
        "diagnostics": diagnostics,
        "needs_review": diagnostics["needs_review"],
    }


def _classified_plan_detection(candidate: dict[str, Any], bundle: dict[str, Any]) -> dict[str, Any]:
    """Plan proposals keep their resolved class; unresolved outlines are never canopies."""

    label, confidence, diagnostics = classify_plan_projection(candidate, bundle)
    if candidate.get("vector_refinement"):
        diagnostics["vector_refinement"] = candidate["vector_refinement"]
    diagnostics["view_family"] = "plan"
    diagnostics["view_routing"] = bundle.get("view_routing")
    if bundle.get("text_preprocessing"):
        diagnostics["text_preprocessing"] = bundle["text_preprocessing"]
        if bundle["text_preprocessing"]["status"] in {"failed", "unavailable", "disabled"}:
            diagnostics["needs_review"] = True
            diagnostics.setdefault("review_reasons", []).append("text_preprocessing")
    assembly_diagnostics = candidate.get("assembly_diagnostics")
    if isinstance(assembly_diagnostics, dict):
        diagnostics.update(assembly_diagnostics)
    diagnostics["candidate_source"] = candidate.get("source")
    diagnostics["yolo_score"] = round(float(candidate.get("yolo_score") or 0.0), 3)
    return {
        **candidate,
        "class": label,
        "vision_class": str(candidate.get("vision_class") or label),
        "confidence": confidence,
        "system_type": diagnostics["system_type"],
        "diagnostics": diagnostics,
        "needs_review": diagnostics["needs_review"],
    }


def run_pipeline_job(
    job_id: str,
    settings: Settings,
    storage: ObjectStorage,
    state: StateStore,
    *,
    model_path_override: Path | None = None,
) -> dict[str, Any]:
    # The embedded GPU API can receive multiple pages from one extraction.
    # Serialize its PDF/model work to protect MuPDF and GPU memory.
    with GPU_PIPELINE_LOCK if settings.yolo_require_cuda else nullcontext():
        return _run_pipeline_job(job_id, settings, storage, state, model_path_override=model_path_override)


def _run_pipeline_job(
    job_id: str,
    settings: Settings,
    storage: ObjectStorage,
    state: StateStore,
    *,
    model_path_override: Path | None = None,
) -> dict[str, Any]:
    record = state.get(job_id)
    if not record:
        raise KeyError(job_id)
    config = JobConfig.model_validate(record["config"])
    render_dpi = calibrated_render_dpi(config.dpi, config.sam_mode, config.model_reference)
    if render_dpi != config.dpi:
        _log(state, job_id, f"Using checkpoint-calibrated {render_dpi} DPI (requested {config.dpi}).")
        config = config.model_copy(update={"dpi": render_dpi})
        state.update(job_id, lambda record: record["config"].update(dpi=render_dpi))
    model_provenance = (
        config.model_reference.model_dump(mode="json", exclude_none=True) if config.model_reference else None
    )

    try:
        job_started = time.perf_counter()
        stage_timings: dict[str, float] = {}
        _stage(state, job_id, "render_extract_pdf", 10)
        stage_started = time.perf_counter()
        pdf_bytes = storage.get_bytes(config.pdf_key)
        document_context = config.document_context
        if config.document_context_key:
            document_context = storage.get_json(config.document_context_key)
        bundle, page_png = render_and_extract(pdf_bytes, config.page_number, config.dpi, settings=settings,
                                             **({"document_context": document_context,
                                                 "document_page_number": (document_context or {}).get("current_page_number", config.page_number)}
                                                if document_context else {}))
        if config.sam_mode in YOLO_MODES and config.view_family == "auto":
            auto_route = routed_family(bundle, "auto", settings.view_family_default)
            if "plan" in auto_route["detector_families"]:
                from ..model_catalog import catalog_entry
                plan_dpi = catalog_entry("auto_latest", PLAN_FAMILY)["inference"]["render_dpi"]
                if config.dpi != plan_dpi:
                    from .document_context import describe_page
                    cached_page = {**describe_page(bundle), "inference_texts": bundle["texts"],
                                   "page_number": (document_context or {}).get("current_page_number", config.page_number)}
                    cached_context = {**(document_context or {}), "pages": [
                        p for p in (document_context or {}).get("pages", []) if p["page_number"] != cached_page["page_number"]] + [cached_page]}
                    config = config.model_copy(update={"dpi": plan_dpi})
                    state.update(job_id, lambda record: record["config"].update(dpi=plan_dpi))
                    bundle, page_png = render_and_extract(pdf_bytes, config.page_number, plan_dpi, settings=settings,
                        document_context=cached_context, document_page_number=cached_page["page_number"])
        text_processing = bundle["text_preprocessing"]
        if text_processing["status"] in {"failed", "unavailable", "disabled"}:
            _warn(state, job_id, "PDF has no readable native text; Luna text-anchor recovery " + text_processing["status"] + ". Results require review.")
        _log(state, job_id, "PDF text preprocessing before YOLO render: " + text_processing["status"] +
             (" with " + text_processing["model"] if text_processing.get("model") else "") +
             "; recovered " + str(text_processing["recovered_text_lines"]) + " spatial text line(s).")
        render_elapsed = time.perf_counter() - stage_started
        stage_timings["render_extract_pdf"] = round(render_elapsed, 3)
        page_key = _artifact_key(job_id, "page.png")
        vector_key = _artifact_key(job_id, "vector_extraction.json")
        storage.put_bytes(page_key, page_png, "image/png")
        storage.put_json(vector_key, bundle)
        _log(
            state,
            job_id,
            (
                "PDF probe: "
                f"vector={bundle['has_vector_linework']} text={bundle['has_text']} "
                f"embedded_images={bundle['embedded_images_count']} "
                f"vector_lines_kept={bundle.get('vector_line_count_kept', len(bundle.get('lines', [])))} "
                f"raw_vector_lines={bundle.get('vector_line_count_raw', len(bundle.get('lines', [])))} "
                f"render_extract_seconds={render_elapsed:.2f}"
            ),
        )
        if config.exemplar_metadata and config.exemplar_metadata.boxes_px:
            _log(
                state,
                job_id,
                (
                    f"Loaded {len(config.exemplar_metadata.boxes_px)} exemplar box prompt(s) "
                    f"from page {config.exemplar_metadata.page_number}."
                ),
            )
            if (
                config.exemplar_metadata.rendered_image_width
                and config.exemplar_metadata.rendered_image_height
                and (
                    config.exemplar_metadata.rendered_image_width != bundle["image_width"]
                    or config.exemplar_metadata.rendered_image_height != bundle["image_height"]
                )
            ):
                _log(
                    state,
                    job_id,
                    (
                        "Exemplar render size differs from target page render size; "
                        "SAM box prompts use absolute pixel coordinates."
                    ),
                )

        # Route the page before any proposal is generated. Plan pages skip the
        # elevation slab heuristics, the elevation assembly rules and SAM prompts.
        routing = routed_family(bundle, config.view_family, settings.view_family_default)
        plan_page = routing["view_family"] == "plan"
        bundle["view_family"] = routing["view_family"]
        bundle["view_routing"] = routing
        if plan_page:
            # Rebuild the text context so plan-projection confusers become vetoes.
            prepare_classification_context(bundle)
        _log(
            state,
            job_id,
            (
                f"View routing: family={routing['view_family']} sheet_type={routing['sheet_type']} "
                f"source={routing['source']} confidence={routing['confidence']}"
                + (f" evidence={routing['evidence']!r}" if routing.get("evidence") else "")
            ),
        )

        _stage(state, job_id, "candidate_generation", 30)
        stage_started = time.perf_counter()
        if plan_page:
            vector_candidates: list[dict[str, Any]] = []
            raster_candidates: list[dict[str, Any]] = []
            _log(state, job_id, "Plan page: elevation vector/raster slab proposals skipped.")
        else:
            vector_candidates = generate_vector_candidates(bundle)
            raster_candidates = generate_raster_candidates(page_png, bundle) if not vector_candidates else []
        candidate_elapsed = time.perf_counter() - stage_started
        stage_timings["candidate_generation"] = round(candidate_elapsed, 3)
        _log(
            state,
            job_id,
            (
                f"Generated {len(vector_candidates)} vector and {len(raster_candidates)} raster candidates "
                f"in {candidate_elapsed:.2f}s."
            ),
        )

        _stage(state, job_id, "vision_yolo_segmentation", 45)
        yolo_candidates: list[dict[str, Any]] = []
        yolo_primary_candidates: list[dict[str, Any]] = []
        yolo_assembly_candidates: list[dict[str, Any]] = []
        yolo_logs: list[str] = []
        if config.sam_mode in YOLO_MODES:
            stage_started = time.perf_counter()
            image = Image.open(BytesIO(page_png)).convert("RGB")
            if settings.runpod_serverless_enabled:
                from ..services.runpod_inference import run_remote_yolo_parts
                from .document_context import describe_page
                current_page = int(bundle.get("document_page_number") or config.page_number)
                cached_page = {**describe_page(bundle), "inference_texts": bundle["texts"], "page_number": current_page}
                remote_context = {**(document_context or {}), "current_page_number": current_page,
                                  "pages": [p for p in (document_context or {}).get("pages", [])
                                            if p["page_number"] != current_page] + [cached_page]}
                remote_config = config.model_copy(update={"document_context_key": None, "document_context":
                    remote_context})
                yolo_candidates, yolo_logs, gpu_metrics = run_remote_yolo_parts(pdf_bytes, remote_config, settings)
                state.update(job_id, lambda record: record.setdefault("metrics", {}).update(gpu_metrics))
            else:
                yolo_candidates, yolo_logs, gpu_metrics = run_routed_yolo_parts(
                    image, bundle, settings, config.model_reference, model_path_override, config.view_family)
                state.update(job_id, lambda record: record.setdefault("metrics", {}).update(gpu_metrics))
            yolo_assembly_candidates, assembly_logs = assemble_routed_parts(yolo_candidates, bundle)
            yolo_has_parts = any(candidate.get("source") == "yolo" and (
                is_plan_part_class(str(candidate.get("vision_class") or ""))
                or is_canopy_part_class(str(candidate.get("vision_class") or ""))) for candidate in yolo_candidates)
            if yolo_assembly_candidates:
                yolo_primary_candidates = yolo_assembly_candidates
            elif yolo_has_parts:
                yolo_primary_candidates = []
                _warn(
                    state,
                    job_id,
                    (
                        "YOLO part detector produced parts but no canopy assemblies; "
                        "no detections will be emitted in strict vision_yolo mode."
                        if config.sam_mode == "vision_yolo"
                        else "YOLO part detector produced parts but no canopy assemblies; using geometry/SAM fallback candidates."
                    ),
                )
            elif plan_page:
                yolo_primary_candidates = []
            else:
                yolo_primary_candidates = yolo_candidates
            stage_timings["vision_yolo_segmentation"] = round(time.perf_counter() - stage_started, 3)
            postprocess_logs = [*yolo_logs, *assembly_logs] if yolo_has_parts or yolo_assembly_candidates else yolo_logs
            for message in postprocess_logs:
                _log(state, job_id, message)
            if not yolo_primary_candidates:
                _warn(
                    state,
                    job_id,
                    (
                        "YOLO vision model produced no candidates; no detections will be emitted in strict vision_yolo mode."
                        if config.sam_mode == "vision_yolo"
                        else "YOLO vision model produced no candidates; using geometry/SAM fallback candidates."
                    ),
                )
        else:
            stage_timings["vision_yolo_segmentation"] = 0.0
            _log(state, job_id, "YOLO vision model skipped for this segmentation mode.")

        _stage(state, job_id, "sam3_segmentation", 55)
        prompts = config.text_prompts or settings.default_prompts
        sam_candidates: list[dict[str, Any]] = []
        sam_candidates_for_merge: list[dict[str, Any]] = []
        sam_logs: list[str] = []
        if config.sam_mode in SAM_MODES and plan_page:
            stage_timings["sam3_segmentation"] = 0.0
            _log(state, job_id, "SAM 3 skipped on a plan page; canopy text prompts describe elevations.")
        elif config.sam_mode in SAM_MODES:
            stage_started = time.perf_counter()
            image = Image.open(BytesIO(page_png)).convert("RGB")
            geometry_boxes_px = (
                _hybrid_sam_box_prompts(vector_candidates, bundle)
                if config.sam_mode == "hybrid_vector_sam3"
                else _candidate_box_prompts(yolo_primary_candidates, bundle)
                if config.sam_mode == "hybrid_vision_sam3"
                else []
            )
            if geometry_boxes_px:
                _log(state, job_id, f"Prepared {len(geometry_boxes_px)} hybrid box prompt(s) for SAM 3.")
            sam_candidates, sam_logs = run_sam3_segmentation(
                image,
                bundle,
                prompts,
                config.exemplar_metadata.model_dump() if config.exemplar_metadata else None,
                settings,
                geometry_boxes_px=geometry_boxes_px,
            )
            stage_timings["sam3_segmentation"] = round(time.perf_counter() - stage_started, 3)
            for message in sam_logs:
                _log(state, job_id, message)
            sam_candidates_for_merge = sam_candidates
            if config.sam_mode == "hybrid_vision_sam3" and yolo_primary_candidates:
                yolo_primary_candidates, refinement_logs = refine_candidates_with_sam(
                    yolo_primary_candidates,
                    sam_candidates,
                    min_iou=settings.sam3_refine_min_iou,
                    max_area_ratio=settings.sam3_refine_max_area_ratio,
                )
                sam_candidates_for_merge = []
                for message in refinement_logs:
                    _log(state, job_id, message)
            sam_failure = _sam_failure_log(sam_logs)
            if sam_failure:
                _warn(
                    state,
                    job_id,
                    f"{sam_failure} Using deterministic geometry/vector fallback for this job.",
                )
        else:
            stage_timings["sam3_segmentation"] = 0.0
            _log(state, job_id, f"SAM 3 skipped because sam_mode={config.sam_mode}.")

        for idx, candidate in enumerate(sam_candidates, start=1):
            if candidate.get("mask") is not None:
                mask_key = _artifact_key(job_id, f"sam_masks/mask_{idx:03d}.png")
                storage.put_bytes(mask_key, encode_mask_png(candidate["mask"]), "image/png")
                candidate.pop("mask", None)

        for idx, candidate in enumerate(yolo_candidates, start=1):
            if candidate.get("mask") is not None:
                mask_key = _artifact_key(job_id, f"yolo_masks/mask_{idx:03d}.png")
                storage.put_bytes(mask_key, encode_mask_png(candidate["mask"]), "image/png")
                candidate.pop("mask", None)

        _stage(state, job_id, "merge_polygonize_classify", 75)
        stage_started = time.perf_counter()
        # Vector/raster candidates are deterministic proposal generators, not
        # learned detections. In strict YOLO mode they previously flooded the
        # result whenever the model returned nothing (or simply did not overlap
        # dense drawing linework). Keep them available to explicit geometry and
        # hybrid modes, but never merge them into a vision_yolo result.
        geometry_candidates_for_merge = [] if config.sam_mode == "vision_yolo" else vector_candidates
        raster_candidates_for_merge = [] if config.sam_mode == "vision_yolo" else raster_candidates
        if config.sam_mode == "vision_yolo" and (vector_candidates or raster_candidates):
            _log(
                state,
                job_id,
                (
                    "Strict vision_yolo excluded "
                    f"{len(vector_candidates)} vector and {len(raster_candidates)} raster fallback candidate(s)."
                ),
            )
        merged = merge_candidates(refine_vector_candidates([
            *yolo_primary_candidates, *sam_candidates_for_merge,
            *geometry_candidates_for_merge, *raster_candidates_for_merge,
        ], bundle))
        matched_vectors = sum(c.get("vector_refinement", {}).get("status") == "matched" for c in merged)
        _log(state, job_id, f"Native vectors completed {matched_vectors}/{len(merged)} proposal boundaries; "
             f"scanned {len(bundle.get('vector_callouts', []))} callout code(s) with leaders before linking.")
        contextualized = []
        groups = {(c.get("view_family", bundle["view_family"]), c.get("view_region_id")) for c in merged}
        for family, region_id in sorted(groups, key=str):
            group = [c for c in merged if (c.get("view_family", bundle["view_family"]), c.get("view_region_id")) == (family, region_id)]
            context = _region_bundle(bundle, family, region_id)
            if family != "plan":
                group = add_system_context(group, context, [p for p in yolo_candidates
                    if (p.get("view_family", bundle["view_family"]), p.get("view_region_id")) == (family, region_id)])
            contextualized.extend(group)
        detections = []
        for candidate in _normalize_candidate_ids(contextualized):
            family = candidate.get("view_family", bundle["view_family"])
            context = _region_bundle(bundle, family, candidate.get("view_region_id"))
            detection = _classified_detection(candidate, context)
            detection["diagnostics"]["view_region_id"] = candidate.get("view_region_id")
            region = next((r for r in bundle.get("view_regions", []) if r["id"] == candidate.get("view_region_id")), None)
            if region:
                detection["diagnostics"]["view_region"] = region
            detection["diagnostics"]["detector_model"] = candidate.get("detector_model")
            detection["diagnostics"]["view_localization"] = bundle.get("view_localization")
            if (bundle.get("view_localization") or {}).get("status") == "full_page_fallback":
                detection["needs_review"] = detection["diagnostics"]["needs_review"] = True
                detection["diagnostics"].setdefault("review_reasons", []).append("view_split_unavailable_full_page_dual")
            if candidate.get("model_requires_review"):
                detection["needs_review"] = detection["diagnostics"]["needs_review"] = True
                detection["diagnostics"].setdefault("review_reasons", []).append("model_validation_targets_not_met")
            detections.append(detection)
        classify_elapsed = time.perf_counter() - stage_started
        stage_timings["merge_polygonize_classify"] = round(classify_elapsed, 3)
        _log(state, job_id, f"Merged and classified {len(detections)} detections in {classify_elapsed:.2f}s.")

        stage_started = time.perf_counter()
        geojson = detections_to_geojson(detections, model_reference=model_provenance)
        from .document_context import describe_page, enrich_page_features
        page_context = describe_page(bundle)
        page_context["view_family"] = routing["view_family"]
        page_context["view_routing"] = routing
        page_context["page_number"] = int(bundle.get("document_page_number") or config.page_number)
        page_context["keynote_tags"] = [{"vision_class": "keynote_tag", "bbox_pdf": candidate["bbox_pdf"]}
                                        for candidate in yolo_candidates if candidate.get("vision_class") == "keynote_tag"][:300]
        page_context["features"] = geojson["features"]
        bind_vector_callouts(geojson["features"], bundle)
        enrich_page_features(page_context)
        overlay_png = render_overlay(page_png, detections, config.dpi)

        _stage(state, job_id, "write_artifacts", 90)
        result_key = _artifact_key(job_id, "result.geojson")
        overlay_key = _artifact_key(job_id, "overlay.png")
        diagnostics_key = _artifact_key(job_id, "diagnostics.json")
        storage.put_json(result_key, geojson)
        storage.put_bytes(overlay_key, overlay_png, "image/png")
        stage_timings["write_artifacts"] = round(time.perf_counter() - stage_started, 3)
        storage.put_json(
            diagnostics_key,
            {
                "bundle_summary": {
                    "page_width": bundle["page_width"],
                    "page_height": bundle["page_height"],
                    "image_width": bundle["image_width"],
                    "image_height": bundle["image_height"],
                    "has_vector_linework": bundle["has_vector_linework"],
                    "has_text": bundle["has_text"],
                    "embedded_images_count": bundle["embedded_images_count"],
                    "text_preprocessing": bundle["text_preprocessing"],
                    "view_routing": routing,
                    "page_context": {key: value for key, value in page_context.items() if key != "features"},
                },
                "exemplar_metadata": config.exemplar_metadata.model_dump(mode="json")
                if config.exemplar_metadata
                else None,
                "model_reference": model_provenance,
                "detections": detections,
                "stage_timings_seconds": stage_timings,
            },
        )

        def complete(record: dict[str, Any]) -> None:
            pipeline_seconds = time.perf_counter() - job_started
            record["status"] = "completed"
            record["stage"] = "completed"
            record["progress"] = 100
            record.setdefault("logs", []).append(f"Pipeline completed in {pipeline_seconds:.2f}s.")
            record.setdefault("metrics", {}).update(
                {
                    "completed_at": utc_now(),
                    "pipeline_seconds": round(pipeline_seconds, 3),
                    "detections_count": len(detections),
                    "canopy_count": sum(item["class"] == DETECTION_CLASS for item in detections),
                    "projection_candidate_count": sum(item["class"] == "projection_candidate" for item in detections),
                    "classification_version": PLAN_CLASSIFICATION_VERSION if plan_page else CLASSIFICATION_VERSION,
                    "document_context_version": (document_context or {}).get("version"),
                    "document_context_pages": len((document_context or {}).get("pages") or []),
                    "page_context": {key: value for key, value in page_context.items() if key != "features"},
                    "view_family": routing["view_family"],
                    "view_routing": routing,
                    "inference_render_dpi": config.dpi,
                    "text_preprocessing": bundle["text_preprocessing"],
                    "text_anchored_systems_count": sum(bool(item["diagnostics"].get("text_anchors")) for item in detections),
                    "stage_timings_seconds": stage_timings,
                    "model_reference": model_provenance,
                }
            )
            record["artifacts"].update(
                {
                    "page_render": page_key,
                    "vector_extraction": vector_key,
                    "result": result_key,
                    "overlay": overlay_key,
                    "diagnostics": diagnostics_key,
                }
            )

        state.update(job_id, complete)
        return geojson
    except Exception as exc:
        def fail(record: dict[str, Any]) -> None:
            record["status"] = "failed"
            record["stage"] = "failed"
            record.setdefault("errors", []).append(str(exc))

        state.update(job_id, fail)
        raise
