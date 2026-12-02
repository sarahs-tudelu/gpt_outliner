from __future__ import annotations

from typing import Any
from math import ceil

import fitz

from ..config import Settings
from .system_context import prepare_classification_context
from .text_preprocess import recover_pdf_text
from .drawing_views import inference_anchors
from .vector_geometry import extract_vectors
from .vector_callouts import extract_vector_callouts

MIN_VECTOR_LINE_LENGTH = 5.0
MAX_VECTOR_LINES = 100_000
MAX_CLOSED_PATHS = 20_000


def _point_xy(point: Any) -> list[float]:
    if isinstance(point, (tuple, list)):
        return [float(point[0]), float(point[1])]
    return [float(point.x), float(point.y)]


def render_and_extract(pdf_bytes: bytes, page_number: int, dpi: int, *, settings: Settings | None = None,
                       document_context: dict[str, Any] | None = None,
                       document_page_number: int | None = None) -> tuple[dict[str, Any], bytes]:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    if page_number < 1 or page_number > doc.page_count:
        raise ValueError(f"page_number {page_number} is outside PDF page range 1..{doc.page_count}")

    page = doc.load_page(page_number - 1)
    scale = dpi / 72.0

    vectors = extract_vectors(page)
    lines = vectors["lines"]
    shape_lines = vectors["shape_lines"]
    fill_edges = vectors["fill_edges"]
    closed_paths = vectors["closed_paths"][:MAX_CLOSED_PATHS]
    raw_line_segments = vectors["vector_line_count_raw"]
    skipped_short_lines = vectors["vector_short_lines_skipped"]

    line_limit_applied = len(lines) > MAX_VECTOR_LINES
    if line_limit_applied:
        lines = sorted(lines, key=lambda line: line.get("length", 0.0), reverse=True)[:MAX_VECTOR_LINES]
    # Brick and tile hatching can exceed the cap several times over. Truncating in
    # drawing order dropped canopy outlines drawn after the hatch; keep the longest.
    shape_line_limit_applied = len(shape_lines) > MAX_VECTOR_LINES
    if shape_line_limit_applied:
        shape_lines = sorted(shape_lines, key=lambda line: line.get("length", 0.0), reverse=True)[:MAX_VECTOR_LINES]
    if len(fill_edges) > MAX_VECTOR_LINES:
        fill_edges = sorted(fill_edges, key=lambda e: abs(e[2] - e[0]) + abs(e[3] - e[1]), reverse=True)[:MAX_VECTOR_LINES]

    text_blocks: list[dict[str, Any]] = []
    # Preserve individual lines: one block can contain a whole keynote table or
    # several labels, whose combined bounds cannot bind to one graphic reliably.
    for block in page.get_text("dict", flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES).get("blocks", []):
        for line in block.get("lines", []):
            clean_text = " ".join(" ".join(span.get("text", "") for span in line.get("spans", [])).split())
            if clean_text:
                text_blocks.append({"bbox": [float(v) for v in line["bbox"]], "text": clean_text, "source": "pdf_text"})

    # MuPDF text/drawing coordinates are unrotated, while get_pixmap respects
    # page rotation. Put all native evidence into the YOLO image's page frame.
    if page.rotation:
        matrix = page.rotation_matrix
        for line in {id(row): row for row in [*lines, *shape_lines]}.values():
            start = fitz.Point(line["x1"], line["y1"]) * matrix
            end = fitz.Point(line["x2"], line["y2"]) * matrix
            line.update(x1=start.x, y1=start.y, x2=end.x, y2=end.y)
        for edge in fill_edges:
            start, end = fitz.Point(edge[0], edge[1]) * matrix, fitz.Point(edge[2], edge[3]) * matrix
            edge[:] = [start.x, start.y, end.x, end.y]
        for path in closed_paths:
            path["points"] = [_point_xy(fitz.Point(point) * matrix) for point in path["points"]]
            path["bbox"] = list(fitz.Rect(path["bbox"]) * matrix)
        for text in text_blocks:
            text["bbox"] = list(fitz.Rect(text["bbox"]) * matrix)

    bundle = {
        "page_number": page_number,
        "dpi": dpi,
        "page_rotation": page.rotation,
        "coordinate_space": "rendered_page_points",
        "page_width": float(page.rect.width),
        "page_height": float(page.rect.height),
        "image_width": ceil(page.rect.width * scale),
        "image_height": ceil(page.rect.height * scale),
        "has_vector_linework": bool(lines or closed_paths),
        "has_text": bool(text_blocks),
        "embedded_images_count": len(page.get_images(full=True)),
        "lines": lines,
        "shape_lines": shape_lines,
        "vector_shape_line_limit_applied": shape_line_limit_applied,
        "closed_paths": closed_paths,
        "fill_edges": fill_edges,
        "texts": text_blocks,
        "vector_line_count_raw": raw_line_segments,
        "vector_line_count_kept": len(lines),
        "vector_short_lines_skipped": skipped_short_lines,
        "vector_line_min_length": MIN_VECTOR_LINE_LENGTH,
        "vector_line_limit_applied": line_limit_applied,
    }
    # Extract text and leader geometry from the PDF itself before creating the
    # image consumed by YOLO. Textless PDFs use separate Luna reading tiles.
    if document_context:
        bundle["document_context"] = document_context
        bundle["document_page_number"] = document_page_number or page_number
    cached = next((item for item in (document_context or {}).get("pages", [])
                   if item["page_number"] == (document_page_number or page_number)), {})
    same_frame = (cached.get("page_width") == bundle["page_width"]
                  and cached.get("page_height") == bundle["page_height"])
    if same_frame and (cached.get("text_preprocessing") or {}).get("status") in {"native", "recovered"}:
        bundle["texts"] = cached.get("inference_texts", bundle["texts"])
        bundle["text_preprocessing"] = cached["text_preprocessing"]
        bundle["has_text"] = bool(bundle["texts"])
    else:
        recover_pdf_text(page, bundle, settings)
    bundle["vector_callouts"] = extract_vector_callouts(page, bundle)
    prepare_classification_context(bundle)
    bundle["inference_anchors"] = inference_anchors(page, bundle)
    from .view_localization import VERSION as VIEW_LOCALIZATION_VERSION, localize_views
    cached_localization = cached.get("view_localization") or {}
    if (same_frame and cached_localization.get("complete") and "view_regions" in cached
            and cached_localization.get("version") == VIEW_LOCALIZATION_VERSION):
        bundle["view_regions"] = cached["view_regions"]
        bundle["view_localization"] = cached["view_localization"]
    elif (same_frame and cached_localization.get("status") == "full_page_fallback"
          and cached_localization.get("version") == VIEW_LOCALIZATION_VERSION):
        # Both queued family jobs must use the same full-page coverage decision.
        # Re-localizing one child could narrow it and leave gaps between passes.
        bundle["view_localization"] = cached_localization
    else:
        localize_views(page, bundle, settings)
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
    png_bytes = pix.tobytes("png")
    bundle.update(image_width=pix.width, image_height=pix.height)
    doc.close()
    return bundle, png_bytes
