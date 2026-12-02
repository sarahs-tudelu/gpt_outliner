"""Keep a graphic's view family and explicit viewport separate from its sheet."""
from __future__ import annotations

import math
from typing import Any


def feature_view_family(feature: dict[str, Any], default: str = "elevation") -> str:
    properties = feature.get("properties") or {}
    diagnostics = properties.get("diagnostics") or {}
    if properties.get("class") == "projection_candidate":
        return "plan"
    for key in ("view_family", "view_type"):
        if diagnostics.get(key) in {"plan", "elevation"}:
            return diagnostics[key]
    return default if default in {"plan", "elevation"} else "elevation"


def _box(value: Any) -> list[float] | None:
    if not isinstance(value, (tuple, list)) or len(value) != 4:
        return None
    if any(isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number) for number in value):
        return None
    box = list(value)
    return box if box[0] < box[2] and box[1] < box[3] else None


def explicit_feature_view(feature: dict[str, Any]) -> dict[str, Any] | None:
    """Accept only an explicit viewport whose bounds contain this graphic.

    A family label or a nearby caption alone does not establish a distinct view.
    These coordinates must be in the same displayed PDF frame as the feature.
    """
    properties = feature.get("properties") or {}
    diagnostics = properties.get("diagnostics") or {}
    view_id = diagnostics.get("view_id")
    viewport, graphic = _box(diagnostics.get("view_bbox_pdf")), _box(properties.get("bbox_pdf"))
    if not isinstance(view_id, str) or not view_id.strip() or viewport is None or graphic is None:
        return None
    if not (viewport[0] <= graphic[0] and viewport[1] <= graphic[1]
            and viewport[2] >= graphic[2] and viewport[3] >= graphic[3]):
        return None
    return {"id": view_id.strip(), "bbox_pdf": viewport}


def distinct_views(left: dict[str, Any] | None, right: dict[str, Any] | None) -> bool:
    if left is None or right is None or left["id"] == right["id"]:
        return False
    a, b = left["bbox_pdf"], right["bbox_pdf"]
    return a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]
