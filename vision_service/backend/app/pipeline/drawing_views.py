"""Label-independent inference views for the plan qualification protocol.

Geometry and ordering are checked against the frozen training evaluator. This
module has no dependency on training scripts, which are absent from GPU workers.
"""
from __future__ import annotations

import math
from typing import Any

import fitz

from .tiling import TileWindow, generate_tile_windows

DRAWING_VIEW_POLICY = "drawing_text_anchors_1280_2560_with_full_context_and_grid_fallback"
ANCHOR_TERMS = (
    "CANOPY", "AWNING", "PERGOLA", "TRELLIS", "SHADE STRUCTURE",
    "HANGER ROD", "HANGAR ROD", "10 73", "CAN-", "AW-",
)


def pdf_anchor_occurrences(page: fitz.Page, rect: fitz.Rect,
                           terms: tuple[str, ...] = ANCHOR_TERMS) -> list[dict[str, Any]]:
    """Search native text, then rotate and normalize into the rendered crop."""
    if rect.is_empty or rect.width <= 0 or rect.height <= 0:
        return []
    occurrences, seen = [], set()
    for term in terms:
        for found in page.search_for(term):
            clipped = (fitz.Rect(found) * page.rotation_matrix) & rect
            if clipped.is_empty or clipped.width <= 0 or clipped.height <= 0:
                continue
            key = (term, *(round(value * 10) for value in clipped))
            if key in seen:
                continue
            seen.add(key)
            occurrences.append({
                "term": term, "text": term, "source": "pdf_text", "bbox_pdf": list(clipped),
                "bbox_normalized": [(clipped.x0 - rect.x0) / rect.width,
                                    (clipped.y0 - rect.y0) / rect.height,
                                    (clipped.x1 - rect.x0) / rect.width,
                                    (clipped.y1 - rect.y0) / rect.height],
            })
    return sorted(occurrences, key=lambda row: (row["bbox_normalized"][1],
                                               row["bbox_normalized"][0], row["term"]))


def inference_anchors(page: fitz.Page, bundle: dict[str, Any]) -> list[dict[str, Any]]:
    # Match corpus preprocessing's native-text eligibility. OCR is spatial
    # reading evidence only; it does not supply object labels or canopy identity.
    native_searchable = (bundle.get("text_preprocessing", {}).get("native_text_readable", True)
                         and len(" ".join(page.get_text("text", sort=True).split())) >= 20)
    if native_searchable:
        anchors = pdf_anchor_occurrences(page, fitz.Rect(page.rect))
    else:
        anchors = []
    width, height = float(page.rect.width), float(page.rect.height)
    for entry in bundle.get("texts", []):
        if entry.get("source") == "pdf_text" and native_searchable:
            continue
        try:
            x0, y0, x1, y1 = map(float, entry["bbox"])
        except (KeyError, ValueError, TypeError):
            continue
        if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
            continue
        box = [max(0., x0) / width, max(0., y0) / height,
               min(width, x1) / width, min(height, y1) / height]
        if not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
            continue
        for term in ANCHOR_TERMS:
            if term in str(entry.get("text", "")).upper():
                anchors.append({"term": term, "text": entry["text"], "source": entry.get("source"),
                                "bbox_normalized": box})
    # Crop around local keynote glyph text using a shared definition's meaning.
    # The definition's geometry must never become an anchor on this page.
    from .system_context import CANOPY_TEXT, VETO_TEXT
    context = bundle.get("classification_context") or {}
    for tag in context.get("tag_labels", []):
        definitions = context.get("definitions", {}).get(tag["tag"], [])
        meanings = {row["text"].casefold() for row in definitions}
        if len(meanings) != 1 or not CANOPY_TEXT.search(definitions[0]["text"]) or VETO_TEXT.search(definitions[0]["text"]):
            continue
        x0, y0, x1, y1 = tag["bbox_pdf"]
        anchors.append({"term": "RESOLVED_KEYNOTE", "text": tag["text"], "source": tag.get("source", "pdf_text"),
                        "bbox_normalized": [x0 / width, y0 / height, x1 / width, y1 / height],
                        "resolved_text": definitions[0]["text"]})
    return sorted(anchors, key=lambda row: (row["bbox_normalized"][1],
                                           row["bbox_normalized"][0], row["term"]))


def drawing_windows(width: int, height: int, anchors: list[dict[str, Any]]):
    """Ordered, deduplicated 1280/2560 text views, full context, and 25% grid."""
    # Validate dimensions even when there are no anchors.
    grid = generate_tile_windows(width, height, 2560, .25)
    windows = {}
    for anchor in anchors:
        try:
            x0, y0, x1, y1 = map(float, anchor["bbox_normalized"])
        except (KeyError, ValueError, TypeError):
            continue
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in (x0, y0, x1, y1)) or x1 <= x0 or y1 <= y0:
            continue
        for size, strategy in ((1280, "text_anchor_focus"), (2560, "text_anchor_context")):
            w, h = min(size, width), min(size, height)
            left = max(0, min(width - w, round((x0 + x1) * width / 2 - w / 2)))
            top = max(0, min(height - h, round((y0 + y1) * height / 2 - h / 2)))
            windows.setdefault(TileWindow(left, top, left + w, top + h), strategy)
    windows.setdefault(TileWindow(0, 0, width, height), "full_context")
    for window in grid:
        windows.setdefault(window, "grid_fallback")
    return list(windows.items())


def routed_drawing_windows(width: int, height: int, bundle: dict[str, Any]):
    """Keep anchor crops and complete grid coverage inside each matched viewport."""
    if "view_regions" not in bundle:
        return [(window, strategy, None) for window, strategy in
                drawing_windows(width, height, bundle.get("inference_anchors", []))]
    page_width, page_height = float(bundle["page_width"]), float(bundle["page_height"])
    views = []
    for region in bundle["view_regions"]:
        if region["family"] != bundle.get("view_family"):
            continue
        a, b, c, d = region["bbox_pdf"]
        x0, y0 = max(0, math.floor(a / page_width * width)), max(0, math.floor(b / page_height * height))
        x1, y1 = min(width, math.ceil(c / page_width * width)), min(height, math.ceil(d / page_height * height))
        if x1 <= x0 or y1 <= y0:
            raise ValueError("Empty drawing viewport")
        anchors = []
        for anchor in bundle.get("inference_anchors", []):
            ax, ay, bx, by = anchor["bbox_normalized"]
            if x0 <= (ax + bx) * width / 2 <= x1 and y0 <= (ay + by) * height / 2 <= y1:
                anchors.append({**anchor, "bbox_normalized": [
                    max(0., (ax * width - x0) / (x1 - x0)), max(0., (ay * height - y0) / (y1 - y0)),
                    min(1., (bx * width - x0) / (x1 - x0)), min(1., (by * height - y0) / (y1 - y0))]})
        for window, strategy in drawing_windows(x1 - x0, y1 - y0, anchors):
            views.append((TileWindow(window.x0 + x0, window.y0 + y0, window.x1 + x0, window.y1 + y0),
                          strategy, region))
    return views
