from __future__ import annotations

from typing import Any


def detections_to_geojson(
    detections: list[dict[str, Any]],
    *,
    model_reference: dict[str, Any] | None = None,
) -> dict[str, Any]:
    features: list[dict[str, Any]] = []
    for detection in detections:
        polygon = detection["polygon_pdf"]
        if polygon[0] != polygon[-1]:
            polygon = [*polygon, polygon[0]]
        features.append(
            {
                "type": "Feature",
                "id": detection["id"],
                "geometry": {"type": "Polygon", "coordinates": [polygon]},
                "properties": {
                    "class": detection["class"],
                    "vision_class": detection.get("vision_class"),
                    "system_type": detection.get("system_type"),
                    "confidence": detection["confidence"],
                    "sam_score": detection.get("sam_score", 0.0),
                    "source": detection.get("source"),
                    "bbox_px": detection["bbox_px"],
                    "bbox_pdf": detection["bbox_pdf"],
                    "prompts_used": detection.get("prompts_used", []),
                    "diagnostics": detection["diagnostics"],
                    "needs_review": detection["needs_review"],
                },
            }
        )
    return {
        "type": "FeatureCollection",
        "features": features,
        "model_reference": model_reference,
    }
