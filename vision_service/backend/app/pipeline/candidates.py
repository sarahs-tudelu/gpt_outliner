from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from .coordinates import bbox_area, bbox_from_polygon, bbox_iou, pdf_to_px_bbox, rect_polygon
from .system_context import CANOPY_TEXT, VETO_TEXT, bbox_distance

CANOPY_TERMS = ("CANOPY", "AWNING")
MIN_PARALLEL_EDGE_LINE_WIDTH = 0.7
MAX_PARALLEL_EDGE_CANDIDATES = 120


def _bbox_center(bbox: list[float]) -> tuple[float, float]:
    return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)


def _near_canopy_text(bbox: list[float], texts: list[dict[str, Any]], max_distance: float = 100.0) -> bool:
    cx, cy = _bbox_center(bbox)
    for text in texts:
        if not CANOPY_TEXT.search(text["text"]) or VETO_TEXT.search(text["text"]):
            continue
        text_height = max(1.0, text["bbox"][3] - text["bbox"][1])
        if bbox_distance(bbox, text["bbox"]) <= min(max_distance, 3 * text_height):
            return True
    return False


def _candidate_from_polygon(
    polygon: list[list[float]],
    source: str,
    score: float,
    dpi: int,
    vector_score: float,
    prompts: list[str] | None = None,
) -> dict[str, Any]:
    bbox_pdf = bbox_from_polygon(polygon)
    return {
        "id": "",
        "source": source,
        "polygon_pdf": polygon,
        "bbox_pdf": bbox_pdf,
        "bbox_px": pdf_to_px_bbox(bbox_pdf, dpi),
        "score": score,
        "sam_score": 0.0,
        "vector_geometry_score": vector_score,
        "prompts_used": prompts or [],
        "mask": None,
    }


def generate_vector_candidates(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    dpi = int(bundle["dpi"])
    texts = bundle.get("texts", [])

    for path in bundle.get("closed_paths", []):
        bbox = [float(v) for v in path["bbox"]]
        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]
        if width < 24 or height < 4 or bbox_area(bbox) < 200:
            continue
        aspect = width / max(height, 1.0)
        text_bonus = 0.25 if _near_canopy_text(bbox, texts) else 0.0
        slab_like = aspect >= 2.0 and height <= 90
        if slab_like or text_bonus:
            score = min(0.95, 0.58 + text_bonus + (0.08 if path.get("filled") else 0.0))
            candidates.append(
                _candidate_from_polygon(
                    path["points"],
                    path.get("source", "vector_path"),
                    score,
                    dpi,
                    vector_score=min(1.0, 0.65 + text_bonus),
                )
            )

    candidates.extend(_parallel_edge_candidates(bundle))
    return nms_candidates(candidates, iou_threshold=0.55)


def _parallel_edge_candidates(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    lines = bundle.get("lines", [])
    dpi = int(bundle["dpi"])
    page_height = float(bundle.get("page_height") or 0)
    horizontals: list[dict[str, Any]] = []
    for line in lines:
        line_width = float(line.get("width", 1.0) or 1.0)
        if line_width < MIN_PARALLEL_EDGE_LINE_WIDTH:
            continue
        dx = abs(line["x2"] - line["x1"])
        dy = abs(line["y2"] - line["y1"])
        if dx >= 35 and dy <= max(2.0, dx * 0.05):
            x0, x1 = sorted([line["x1"], line["x2"]])
            y = (line["y1"] + line["y2"]) / 2.0
            if page_height and (y <= 4 or y >= page_height - 4):
                continue
            horizontals.append({"x0": x0, "x1": x1, "y": y, "line_width": line_width})

    candidates: list[dict[str, Any]] = []
    for idx, top in enumerate(horizontals):
        for bottom in horizontals[idx + 1 :]:
            vertical_gap = abs(bottom["y"] - top["y"])
            if vertical_gap < 5 or vertical_gap > 60:
                continue
            overlap = min(top["x1"], bottom["x1"]) - max(top["x0"], bottom["x0"])
            width = max(top["x1"], bottom["x1"]) - min(top["x0"], bottom["x0"])
            if overlap < 35 or overlap / max(width, 1.0) < 0.65:
                continue
            x0 = min(top["x0"], bottom["x0"])
            x1 = max(top["x1"], bottom["x1"])
            y0 = min(top["y"], bottom["y"])
            y1 = max(top["y"], bottom["y"])
            bbox = [x0, y0, x1, y1]
            line_width_score = min(1.0, min(top["line_width"], bottom["line_width"]) / 1.5)
            score = 0.44 + 0.08 * line_width_score
            vector_score = 0.48 + 0.08 * line_width_score
            candidate = _candidate_from_polygon(rect_polygon(bbox), "parallel_edges", score, dpi, vector_score)
            candidate["parallel_edge_widths"] = [round(top["line_width"], 3), round(bottom["line_width"], 3)]
            candidates.append(candidate)
    return sorted(candidates, key=lambda item: (item["score"], bbox_area(item["bbox_pdf"])), reverse=True)[
        :MAX_PARALLEL_EDGE_CANDIDATES
    ]


def generate_raster_candidates(png_bytes: bytes, bundle: dict[str, Any]) -> list[dict[str, Any]]:
    try:
        import cv2
    except Exception:
        return []

    dpi = int(bundle["dpi"])
    image = Image.open(__import__("io").BytesIO(png_bytes)).convert("L")
    arr = np.array(image)
    edges = cv2.Canny(arr, 80, 180)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates: list[dict[str, Any]] = []
    scale = 72.0 / dpi
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w < 60 or h < 8 or h > 240 or w / max(h, 1) < 2.0:
            continue
        bbox_pdf = [x * scale, y * scale, (x + w) * scale, (y + h) * scale]
        candidates.append(
            _candidate_from_polygon(rect_polygon(bbox_pdf), "raster_contour", 0.36, dpi, 0.15)
        )
    return nms_candidates(candidates, iou_threshold=0.5)


def nms_candidates(candidates: list[dict[str, Any]], iou_threshold: float = 0.5) -> list[dict[str, Any]]:
    sorted_candidates = sorted(candidates, key=lambda item: item.get("score", 0), reverse=True)
    kept: list[dict[str, Any]] = []
    for candidate in sorted_candidates:
        if all((candidate.get("view_family"), candidate.get("view_region_id")) !=
               (other.get("view_family"), other.get("view_region_id"))
               or bbox_iou(candidate["bbox_pdf"], other["bbox_pdf"]) < iou_threshold for other in kept):
            candidate["id"] = f"det-{len(kept) + 1:03d}"
            kept.append(candidate)
    return kept


def merge_candidates(*groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for group in groups:
        merged.extend(group)
    return nms_candidates(merged, iou_threshold=0.45)
