from __future__ import annotations

from typing import Any

from fastapi import HTTPException

from ..dependencies import state, storage
from ..models import CorrectionItem, CorrectionRequest
from ..pipeline.overlay import render_overlay


def apply_manual_corrections(job_id: str, request: CorrectionRequest) -> dict[str, Any]:
    record = state().get(job_id)
    if not record:
        raise HTTPException(status_code=404, detail="Job not found.")

    artifacts = record.get("artifacts", {})
    result_key = artifacts.get("result")
    if not result_key or not storage().exists(result_key):
        raise HTTPException(status_code=404, detail="Result not available yet.")

    geojson = storage().get_json(result_key)
    updated_features = _apply_feature_corrections(geojson, request.corrections)
    geojson["features"] = updated_features
    storage().put_json(result_key, geojson)
    storage().put_json(
        f"jobs/{job_id}/corrections.json",
        {"note": request.note, "corrections": request.model_dump(mode="json")},
    )
    _refresh_overlay(record, updated_features)
    _mark_corrected(job_id)
    return {"job_id": job_id, "features": len(updated_features)}


def _apply_feature_corrections(
    geojson: dict[str, Any],
    correction_items: list[CorrectionItem],
) -> list[dict[str, Any]]:
    corrections = {item.feature_id: item for item in correction_items}
    updated_features: list[dict[str, Any]] = []

    for feature in geojson.get("features", []):
        correction = corrections.get(str(feature.get("id")))
        if correction and correction.delete:
            continue
        if correction:
            _patch_feature(feature, correction)
        updated_features.append(feature)

    return updated_features


def _patch_feature(feature: dict[str, Any], correction: CorrectionItem) -> None:
    props = feature.setdefault("properties", {})
    props["manually_corrected"] = True
    if correction.class_label is not None:
        props["class"] = correction.class_label
    if correction.confidence is not None:
        props["confidence"] = correction.confidence
    if correction.needs_review is not None:
        props["needs_review"] = correction.needs_review
        props.setdefault("diagnostics", {})["needs_review"] = correction.needs_review
    if correction.polygon_pdf:
        polygon = correction.polygon_pdf
        if polygon[0] != polygon[-1]:
            polygon = [*polygon, polygon[0]]
        feature["geometry"] = {"type": "Polygon", "coordinates": [polygon]}


def _refresh_overlay(record: dict[str, Any], updated_features: list[dict[str, Any]]) -> None:
    artifacts = record.get("artifacts", {})
    page_key = artifacts.get("page_render")
    overlay_key = artifacts.get("overlay")
    if not page_key or not overlay_key or not storage().exists(page_key):
        return

    detections = [_feature_to_overlay_detection(feature) for feature in updated_features]
    png = render_overlay(storage().get_bytes(page_key), detections, record["config"]["dpi"])
    storage().put_bytes(overlay_key, png, "image/png")


def _feature_to_overlay_detection(feature: dict[str, Any]) -> dict[str, Any]:
    props = feature["properties"]
    polygon = feature["geometry"]["coordinates"][0]
    return {
        "id": feature["id"],
        "polygon_pdf": polygon,
        "bbox_px": props.get("bbox_px", [0, 0, 0, 0]),
        "bbox_pdf": props.get("bbox_pdf", [0, 0, 0, 0]),
        "class": props["class"],
        "confidence": props["confidence"],
        "diagnostics": props.get("diagnostics", {}),
        "needs_review": props.get("needs_review", False),
    }


def _mark_corrected(job_id: str) -> None:
    def mark_corrected(existing: dict[str, Any]) -> None:
        existing.setdefault("logs", []).append("Manual corrections saved.")

    state().update(job_id, mark_corrected)
