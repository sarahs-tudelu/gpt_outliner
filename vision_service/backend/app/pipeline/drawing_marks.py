"""Drawing reference marks read from native PDF vectors and text.

Grid bubbles, section/detail callouts, view titles and scale captions are how a
drawing set cross-references its own sheets. They are read here without a
detector or a language model: a circle drawn as vector curves, the native text
inside it, and the line that leaves it. Every coordinate is in the rendered
(rotated) page frame used by detections and labels. A page without native text
or vector circles simply yields no marks; nothing is guessed from pixels.
"""
from __future__ import annotations

import math
import re
from statistics import median
from typing import Any

import fitz
import numpy as np

MARKS_VERSION = "drawing-marks-v2"
SHEET_CODE = re.compile(r"^[A-Z]{1,3}[-.]?\d{1,4}(?:\.\d{1,3})?[A-Z]?$")
GRID_LABEL = re.compile(r"^(?:\d{1,3}(?:\.\d{1,2})?[A-Z]?|[A-Z]{1,2}(?:\.\d{1,2})?)$")
VIEW_WORDS = re.compile(r"\b(?:PLAN|ELEVATIONS?|SECTIONS?|DETAILS?|VIEW|ENLARGED)\b", re.I)
SCALE_FEET = re.compile(r"(\d+\s+\d+/\d+|\d+/\d+|\d+(?:\.\d+)?)\s*(?:\"|''|IN\b)\s*=\s*1\s*(?:'|FT\b)\s*-?\s*(?:0\s*(?:\"|''))?", re.I)
SCALE_ENGINEERING = re.compile(r"\b1\s*(?:\"|IN\b)\s*=\s*(\d+(?:\.\d+)?)\s*(?:'|FT\b)", re.I)
SCALE_RATIO = re.compile(r"\b1\s*:\s*(\d{1,5})\b")
NOT_TO_SCALE = re.compile(r"\bN\.?\s*T\.?\s*S\.?\b|\bNOT\s+TO\s+SCALE\b", re.I)
MIN_BUBBLE_RADIUS, MAX_BUBBLE_RADIUS = 4.0, 45.0


def _fraction(value: str) -> float:
    total = 0.0
    for part in value.split():
        top, _, bottom = part.partition("/")
        total += float(top) / float(bottom) if bottom else float(top)
    return total


def parse_scale(text: str) -> dict[str, Any] | None:
    """Paper inches per real foot, or an explicit not-to-scale marker."""
    if NOT_TO_SCALE.search(text):
        return {"nts": True, "text": text}
    if match := SCALE_FEET.search(text):
        paper = _fraction(match.group(1))
        return {"paper_in_per_ft": paper, "text": text} if 0 < paper <= 12 else None
    if match := SCALE_ENGINEERING.search(text):
        feet = float(match.group(1))
        return {"paper_in_per_ft": 1 / feet, "text": text} if feet > 0 else None
    if match := SCALE_RATIO.search(text):
        ratio = float(match.group(1))
        return {"paper_in_per_ft": 12 / ratio, "text": text, "ratio": ratio} if ratio > 1 else None
    return None


def _matrix(page: fitz.Page) -> tuple[float, ...]:
    m = page.rotation_matrix
    return (m.a, m.b, m.c, m.d, m.e, m.f)


def _xy(point: Any, m: tuple[float, ...]) -> tuple[float, float]:
    x, y = float(point[0]), float(point[1])
    return (m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5])


def page_primitives(page: fitz.Page) -> dict[str, Any]:
    """Stroked segments, small filled shapes and vector circles in the rendered page frame.

    ``segments`` is an (N, 5) array of x0, y0, x1, y1, stroke width from stroked
    paths only: fill-only paths are text masks, poché and arrowheads, never
    linework, so their edges must not read as extension or cut lines. Small
    filled shapes are kept separately as ``fills`` (arrowhead candidates).
    """
    m = _matrix(page)
    segments: list[tuple[float, float, float, float, float]] = []
    circles: list[dict[str, Any]] = []
    fills: list[list[tuple[float, float]]] = []
    drawings = page.get_cdrawings() if hasattr(page, "get_cdrawings") else page.get_drawings()
    for drawing in drawings:
        width = float(drawing.get("width") or 0.0)
        items = drawing.get("items") or []
        stroked = "s" in str(drawing.get("type") or "s")
        if not stroked:
            rect = drawing.get("rect")
            if rect is not None and drawing.get("fill") not in (None, (1.0, 1.0, 1.0)):
                r = fitz.Rect(rect)
                if max(r.width, r.height) <= 20:
                    points = [_xy(point, m) for item in items if item[0] == "l" for point in item[1:3]]
                    if points:
                        fills.append(points)
        curves = [item for item in items if item[0] == "c"]
        if len(curves) >= 4:
            # A bubble may share its path with a divider line; a rounded
            # rectangle does not qualify because its arc ends are not equidistant.
            points = [_xy(point, m) for item in curves for point in item[1:]]
            xs, ys = [p[0] for p in points], [p[1] for p in points]
            w, h = max(xs) - min(xs), max(ys) - min(ys)
            cx, cy, radius = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2, (w + h) / 4
            ends = [_xy(item[i], m) for item in curves for i in (1, 4)]
            if (w > 0 and abs(w - h) <= 0.12 * max(w, h)
                    and all(abs(math.hypot(x - cx, y - cy) - radius) <= 0.1 * radius for x, y in ends)):
                circles.append({"center": [cx, cy], "radius": radius, "filled": drawing.get("fill") is not None})
        if not stroked:
            continue
        for item in items:
            if item[0] == "l":
                (x0, y0), (x1, y1) = _xy(item[1], m), _xy(item[2], m)
                segments.append((x0, y0, x1, y1, width))
            elif item[0] in {"re", "qu"}:
                if item[0] == "re":
                    r = fitz.Rect(item[1])
                    corners = [(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)]
                else:
                    q = fitz.Quad(item[1])
                    corners = [q.ul, q.ur, q.lr, q.ll]
                pts = [_xy(point, m) for point in corners]
                for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]):
                    segments.append((x0, y0, x1, y1, width))
    array = np.asarray(segments, dtype=float).reshape(-1, 5)
    return {"segments": array, "circles": circles, "fills": fills}


def page_words(page: fitz.Page) -> list[dict[str, Any]]:
    m = page.rotation_matrix
    words = []
    for x0, y0, x1, y1, text, *_ in page.get_text("words"):
        r = fitz.Rect(x0, y0, x1, y1) * m
        words.append({"text": text, "bbox": [r.x0, r.y0, r.x1, r.y1]})
    return words


def page_lines(page: fitz.Page) -> list[dict[str, Any]]:
    """Native text lines with font size and displayed reading direction."""
    m = page.rotation_matrix
    turn = fitz.Matrix(page.rotation)
    lines = []
    for block in page.get_text("dict", flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES).get("blocks", []):
        for line in block.get("lines", []):
            spans = line.get("spans") or []
            text = " ".join(" ".join(span.get("text", "") for span in spans).split())
            if not text:
                continue
            r = fitz.Rect(line["bbox"]) * m
            direction = fitz.Point(line.get("dir") or (1, 0)) * turn
            lines.append({"text": text, "bbox": [r.x0, r.y0, r.x1, r.y1],
                          "size": max(float(span.get("size") or 0) for span in spans),
                          "dir": [round(direction.x, 3), round(direction.y, 3)]})
    return lines


def _segments_near(segments: np.ndarray, box: list[float]) -> np.ndarray:
    if not len(segments):
        return segments
    x0, y0, x1, y1 = box
    lo_x, hi_x = np.minimum(segments[:, 0], segments[:, 2]), np.maximum(segments[:, 0], segments[:, 2])
    lo_y, hi_y = np.minimum(segments[:, 1], segments[:, 3]), np.maximum(segments[:, 1], segments[:, 3])
    return segments[(hi_x >= x0) & (lo_x <= x1) & (hi_y >= y0) & (lo_y <= y1)]


def ray_coverage(segments: np.ndarray, start: tuple[float, float], direction: tuple[float, float], *,
                 tolerance: float = 1.0, limit: float = 1200.0) -> list[list[float]]:
    """Merged [from, to] distances along a ray that collinear pieces cover."""
    dx, dy = direction
    norm = math.hypot(dx, dy) or 1.0
    dx, dy = dx / norm, dy / norm
    sx, sy = start
    if not len(segments):
        return []
    vx0, vy0 = segments[:, 0] - sx, segments[:, 1] - sy
    vx1, vy1 = segments[:, 2] - sx, segments[:, 3] - sy
    along0, along1 = vx0 * dx + vy0 * dy, vx1 * dx + vy1 * dy
    across0, across1 = np.abs(vx0 * dy - vy0 * dx), np.abs(vx1 * dy - vy1 * dx)
    lo, hi = np.maximum(np.minimum(along0, along1), 0.0), np.minimum(np.maximum(along0, along1), limit)
    keep = (across0 <= tolerance) & (across1 <= tolerance) & (hi > lo)
    merged: list[list[float]] = []
    for a, b in sorted(zip(lo[keep].tolist(), hi[keep].tolist())):
        if merged and a <= merged[-1][1] + 0.5:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [[round(a, 2), round(b, 2)] for a, b in merged]


def trace_line(segments: np.ndarray, start: tuple[float, float], direction: tuple[float, float], *,
               max_gap: float = 24.0, tolerance: float = 1.0, limit: float = 6000.0) -> tuple[float, float]:
    """Follow collinear pieces (dashed or dash-dot linetypes) from ``start``.

    Returns the far end reached before a gap longer than ``max_gap``.
    """
    dx, dy = direction
    norm = math.hypot(dx, dy) or 1.0
    reach = 0.0
    for lo, hi in ray_coverage(segments, start, direction, tolerance=tolerance, limit=limit):
        if lo > reach + max_gap:
            break
        reach = max(reach, hi)
    return (float(start[0] + dx / norm * reach), float(start[1] + dy / norm * reach))


def _leaving_lines(segments: np.ndarray, center: list[float], radius: float) -> list[dict[str, Any]]:
    """Straight lines that start on the circle boundary and point away from it."""
    cx, cy = center
    near = _segments_near(segments, [cx - radius - 3, cy - radius - 3, cx + radius + 3, cy + radius + 3])
    found = []
    for x0, y0, x1, y1, _ in near:
        for (ax, ay), (bx, by) in (((x0, y0), (x1, y1)), ((x1, y1), (x0, y0))):
            da, db = math.hypot(ax - cx, ay - cy), math.hypot(bx - cx, by - cy)
            if abs(da - radius) > max(1.5, 0.12 * radius) or db < radius + 2:
                continue
            ux, uy = (bx - ax) / (math.hypot(bx - ax, by - ay) or 1), (by - ay) / (math.hypot(bx - ax, by - ay) or 1)
            rx, ry = (ax - cx) / (da or 1), (ay - cy) / (da or 1)
            if ux * rx + uy * ry < math.cos(math.radians(15)):
                continue
            found.append({"start": [ax, ay], "direction": [ux, uy], "length": math.hypot(bx - ax, by - ay)})
    return sorted(found, key=lambda row: -row["length"])


def _jogged_line_position(segments: np.ndarray, line: dict[str, Any]) -> tuple[float, bool]:
    """Coordinate of the grid line a bubble names, following a dog-leg leader.

    Closely spaced grid lines get their bubbles pushed apart: the leader leaves
    the bubble straight, jogs diagonally, then continues as the grid line. The
    grid line, not the bubble centre, carries the true position.
    """
    (sx, sy), (ux, uy) = line["start"], line["direction"]
    vertical = abs(uy) >= abs(ux)
    end = (sx + ux * line["length"], sy + uy * line["length"])
    near = _segments_near(segments, [end[0] - 60, end[1] - 60, end[0] + 60, end[1] + 60])
    for x0, y0, x1, y1, _ in near:
        for (ax, ay), (bx, by) in (((x0, y0), (x1, y1)), ((x1, y1), (x0, y0))):
            length = math.hypot(bx - ax, by - ay)
            if math.hypot(ax - end[0], ay - end[1]) > 0.8 or length < 2:
                continue
            cosine = ((bx - ax) * ux + (by - ay) * uy) / length
            if not math.cos(math.radians(75)) <= cosine <= math.cos(math.radians(15)):
                continue
            # The jog must hand over to a line that continues in the leader's direction.
            for cx0, cy0, cx1, cy1, _ in near:
                for (px, py), (qx, qy) in (((cx0, cy0), (cx1, cy1)), ((cx1, cy1), (cx0, cy0))):
                    run = math.hypot(qx - px, qy - py)
                    if (run >= 2 and math.hypot(px - bx, py - by) <= 0.8
                            and ((qx - px) * ux + (qy - py) * uy) / run >= math.cos(math.radians(3))):
                        return (bx if vertical else by), True
    return (sx if vertical else sy), False


def _has_divider(segments: np.ndarray, center: list[float], radius: float) -> bool:
    cx, cy = center
    near = _segments_near(segments, [cx - radius, cy - 0.3 * radius, cx + radius, cy + 0.3 * radius])
    for x0, y0, x1, y1, _ in near:
        if abs(y1 - y0) <= 0.1 * radius and abs(x1 - x0) >= 1.3 * radius and abs((y0 + y1) / 2 - cy) <= 0.3 * radius:
            return True
    return False


def find_bubbles(page: fitz.Page, primitives: dict[str, Any] | None = None,
                 words: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Circles that enclose native text: grid bubbles and detail/section callouts."""
    primitives = primitives or page_primitives(page)
    words = words if words is not None else page_words(page)
    segments = primitives["segments"]
    centers = np.asarray([[(w["bbox"][0] + w["bbox"][2]) / 2, (w["bbox"][1] + w["bbox"][3]) / 2] for w in words]).reshape(-1, 2)
    bubbles, seen = [], set()
    for circle in primitives["circles"]:
        (cx, cy), radius = circle["center"], circle["radius"]
        if not MIN_BUBBLE_RADIUS <= radius <= MAX_BUBBLE_RADIUS or circle["filled"] and not len(centers):
            continue
        key = (round(cx), round(cy), round(radius))
        if key in seen:
            continue
        seen.add(key)
        inside = np.flatnonzero(np.hypot(centers[:, 0] - cx, centers[:, 1] - cy) <= 0.9 * radius) if len(centers) else []
        tokens = sorted(({"text": words[i]["text"].strip(), "y": centers[i, 1], "x": centers[i, 0]} for i in inside),
                        key=lambda t: (t["y"], t["x"]))
        tokens = [t for t in tokens if t["text"] and set(t["text"]) - set("_-")]
        if not tokens:
            continue
        bubble = {"center": [round(cx, 2), round(cy, 2)], "radius": round(radius, 2),
                  "tokens": [t["text"] for t in tokens]}
        sheets = [t for t in tokens if SHEET_CODE.match(t["text"].upper())]
        if sheets and len(tokens) >= 2:
            sheet = sheets[-1]
            others = [t for t in tokens if t is not sheet and re.fullmatch(r"[A-Z0-9]{1,3}", t["text"].upper())]
            above = [t for t in others if t["y"] < cy] if _has_divider(segments, [cx, cy], radius) else []
            detail = (above or others or [None])[0]
            bubble.update(kind="callout", sheet_code=re.sub(r"[\s\-_]", "", sheet["text"]).upper(),
                          detail=detail["text"].upper() if detail else None)
            # A section/detail marker sits at the end of its cut line. Keep the
            # longest traced line, plus its raw coverage so a consumer can accept
            # a cut that is interrupted where it crosses other linework.
            traced = []
            for line in _leaving_lines(segments, [cx, cy], radius):
                start, direction = tuple(line["start"]), tuple(line["direction"])
                end = trace_line(segments, start, direction)
                traced.append((math.hypot(end[0] - start[0], end[1] - start[1]), start, direction, end))
            if traced:
                length, start, direction, end = max(traced)
                bubble["cut_line"] = [[round(float(v), 2) for v in start], [round(float(v), 2) for v in end]]
                bubble["cut_ray"] = {"start": [round(float(v), 2) for v in start],
                                     "direction": [round(float(v), 4) for v in direction],
                                     "coverage": ray_coverage(segments, start, direction)}
        elif len(tokens) == 1 and GRID_LABEL.match(tokens[0]["text"].upper()) and not SHEET_CODE.match(tokens[0]["text"].upper()):
            bubble.update(kind="grid", label=tokens[0]["text"].upper())
            lines = [line for line in _leaving_lines(segments, [cx, cy], radius)
                     if max(abs(line["direction"][0]), abs(line["direction"][1])) >= math.cos(math.radians(5))]
            if lines:
                ux, uy = lines[0]["direction"]
                bubble["line_axis"] = "x" if abs(uy) >= abs(ux) else "y"
                position, jogged = _jogged_line_position(segments, lines[0])
                bubble["line_position"] = round(float(position), 2)
                if jogged:
                    bubble["jogged"] = True
        else:
            continue
        bubbles.append(bubble)
    return bubbles


def grid_lines(bubbles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group grid bubbles into rows (vertical grid lines) and columns.

    A row is the set of grid lines one view shows along one axis. ``axis`` names
    the page coordinate a grid line fixes: ``x`` for vertical lines.
    """
    grids = [b for b in bubbles if b.get("kind") == "grid"]
    groups: list[dict[str, Any]] = []
    for axis, along, across in (("x", 0, 1), ("y", 1, 0)):
        members = [b for b in grids if b.get("line_axis", axis) == axis]
        # Side-by-side views can print their grid rows on one baseline; keep
        # each view's row separate so a repeated label never merges two views.
        members.sort(key=lambda b: (str(b.get("view") or ""), b["center"][across], b["center"][along]))
        current: list[dict[str, Any]] = []
        for bubble in members:
            if current and (bubble.get("view") != current[-1].get("view")
                            or abs(bubble["center"][across] - current[-1]["center"][across]) > 0.6 * bubble["radius"]
                            or any(b["label"] == bubble["label"] for b in current)):
                groups.append(_grid_group(axis, current, along, across))
                current = []
            current.append(bubble)
        if current:
            groups.append(_grid_group(axis, current, along, across))
    # A lone bubble cannot establish an axis direction; keep only real rows.
    return [group for group in groups if len(group["lines"]) >= 2]


def _grid_group(axis: str, members: list[dict[str, Any]], along: int, across: int) -> dict[str, Any]:
    ordered = sorted(members, key=lambda b: b["center"][along])
    lines, labels = [], set()
    for bubble in ordered:
        if bubble["label"] in labels:
            continue
        labels.add(bubble["label"])
        lines.append({"label": bubble["label"], "position": bubble.get("line_position", bubble["center"][along]),
                      **({"jogged": True} if bubble.get("jogged") else {})})
    lines.sort(key=lambda line: line["position"])
    return {"axis": axis, "offset": round(median(b["center"][across] for b in members), 2),
            "radius": round(median(b["radius"] for b in members), 2), "lines": lines,
            "explicit_axis": all("line_axis" in b for b in members), "view": members[0].get("view")}


def view_titles(lines: list[dict[str, Any]], page_width: float, page_height: float) -> list[dict[str, Any]]:
    """View captions with their number token and the scale printed with them."""
    sizes = [line["size"] for line in lines if line["size"] > 0]
    typical = median(sizes) if sizes else 0.0
    titles = []
    for line in lines:
        box, size = line["bbox"], line["size"]
        if not VIEW_WORDS.search(line["text"]) or size < 1.2 * typical or abs(line["dir"][1]) > 0.5:
            continue
        height = box[3] - box[1]
        number = None
        for other in lines:
            ob = other["bbox"]
            if (other is not line and re.fullmatch(r"[A-Z0-9]{1,3}", other["text"].upper())
                    and ob[2] <= box[0] + 2 and ob[2] >= box[0] - 4 * height
                    and abs((ob[1] + ob[3]) / 2 - (box[1] + box[3]) / 2) <= height):
                if number is None or ob[2] > number["bbox"][2]:
                    number = other
        scale = None
        for other in lines:
            ob = other["bbox"]
            parsed = parse_scale(other["text"])
            if (parsed and 0 <= ob[1] - box[1] <= 3 * height + 2
                    and ob[0] <= box[2] and ob[2] >= box[0] - 4 * height):
                if scale is None or ob[1] < scale["bbox"][1]:
                    scale = {**parsed, "bbox": ob}
        text, number_text = line["text"], number["text"].upper() if number else None
        leading = re.match(r"\s*([A-Z]?\d{1,3}[A-Z]?)\s+(?=\S)", text.upper())
        if number_text is None and leading:
            # "1 FIRST FLOOR PLAN - AREA B": the view number shares the title line.
            number_text, text = leading.group(1), text[leading.end():]
        if number_text is None and scale is None:
            continue
        titles.append({"title": text, "bbox": [round(v, 2) for v in box],
                       "number": number_text,
                       **({"scale": {k: v for k, v in scale.items() if k != "bbox"}} if scale else {}),
                       "in_title_block": box[0] >= 0.86 * page_width})
    return titles


def assign_view(bbox: list[float], marks: dict[str, Any] | None,
                view_regions: list[dict[str, Any]] | None = None) -> dict[str, Any] | None:
    """The view that owns a graphic: an explicit viewport, else the caption below it.

    Architectural views carry their title under the drawing, so a graphic belongs
    to the nearest title row below it; within that row, titles split the sheet
    into columns starting at each title's left edge.
    """
    titles = [t for t in (marks or {}).get("view_titles") or [] if not t.get("in_title_block")]
    cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    for region in view_regions or []:
        x0, y0, x1, y1 = region["bbox_pdf"]
        if x0 <= cx <= x1 and y0 <= cy <= y1:
            inside = [t for t in titles if x0 <= (t["bbox"][0] + t["bbox"][2]) / 2 <= x1
                      and y0 <= (t["bbox"][1] + t["bbox"][3]) / 2 <= y1]
            title = inside[0] if len(inside) == 1 else None
            return {"source": "view_region", "view_id": region.get("id"), "family": region.get("family"),
                    "title": (title or {}).get("title") or region.get("title"), "number": (title or {}).get("number"),
                    "scale": (title or {}).get("scale"), "bbox_pdf": region["bbox_pdf"]}
    below = [t for t in titles if t["bbox"][1] >= cy]
    if not below:
        return None
    top = min(t["bbox"][1] for t in below)
    height = max(1.0, min(t["bbox"][3] - t["bbox"][1] for t in below))
    row = sorted((t for t in below if t["bbox"][1] <= top + 1.5 * height), key=lambda t: t["bbox"][0])
    margin = 4 * height
    owner = row[0]
    for title in row:
        if title["bbox"][0] - margin <= cx:
            owner = title
    return {"source": "caption_below", "title": owner["title"], "number": owner.get("number"),
            "scale": owner.get("scale"), "title_bbox": owner["bbox"]}


def scale_captions(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    captions = []
    for line in lines:
        if not re.search(r"\bSCALE\b|=|\bN\.?T\.?S\b", line["text"], re.I):
            continue
        parsed = parse_scale(line["text"])
        if parsed:
            captions.append({**parsed, "bbox": [round(v, 2) for v in line["bbox"]]})
    return captions


def extract_drawing_marks(page: fitz.Page, *, primitives: dict[str, Any] | None = None,
                          words: list[dict[str, Any]] | None = None,
                          lines: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Page-level reference marks; safe to cache per source page."""
    primitives = primitives or page_primitives(page)
    words = words if words is not None else page_words(page)
    lines = lines if lines is not None else page_lines(page)
    bubbles = find_bubbles(page, primitives, words)
    width, height = float(page.rect.width), float(page.rect.height)
    titles = view_titles(lines, width, height)
    from .building_directions import north_arrows
    arrows = north_arrows(lines, primitives)
    for arrow in arrows:
        arrow["view"] = (assign_view(arrow["bbox"], {"view_titles": titles}) or {}).get("title")
    for bubble in bubbles:
        (cx, cy), r = bubble["center"], bubble["radius"]
        bubble["view"] = (assign_view([cx - r, cy - r, cx + r, cy + r], {"view_titles": titles}) or {}).get("title")
    return {"version": MARKS_VERSION, "page_width": width, "page_height": height,
            "grid_bubbles": [b for b in bubbles if b["kind"] == "grid"],
            "grid_lines": grid_lines(bubbles),
            "callouts": [b for b in bubbles if b["kind"] == "callout"],
            "view_titles": titles,
            "north_arrows": arrows,
            "scale_captions": scale_captions(lines),
            "vector_segment_count": int(len(primitives["segments"]))}
