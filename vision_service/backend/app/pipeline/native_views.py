"""Rule-based drawing viewports for native-vector sheets (no model calls).

A split is ``confident`` only when every view title establishes its family from
its own wording and every substantial ink cluster belongs to exactly one titled
view.  Anything else is a ``fallback`` with explicit reasons, so the vision
reader stays the exception path.  All boxes use the rendered/rotated PDF frame,
matching ``view_localization.validate_regions``; nothing here detects canopies.
"""
from __future__ import annotations

import math
import re
from typing import Any

import cv2
import fitz
import numpy as np

NATIVE_VIEWS_VERSION = "native-views-v3"
RENDER_DPI = 36.0
INK_LEVEL = 245
FINE_GAP_PT = 10.0
VIEW_GAP_PT = 26.0
FRAME_FRACTION = 0.8
MINOR_INK_PT2 = 54.0 * 54.0
TITLE_FONT_RATIO = 1.3
REGION_MARGIN_PT = 6.0

NOUN = re.compile(r"\b((?:KEY|FLOOR|SITE|ROOF)?PLANS?|RCP|MAPS?|ELEVATIONS?|SECTIONS?|DETAILS?|PROFILES?|"
                  r"ISOMETRICS?|AXONOMETRICS?|PERSPECTIVES?|SCHEDULES?|LEGENDS?|NOTES|KEYNOTES|ABBREVIATIONS|"
                  r"INDEX|SYMBOLS|DIAGRAMS?|RISERS?|TABLES?)\b")
PLAN_NOUNS = frozenset({"PLAN", "KEYPLAN", "FLOORPLAN", "SITEPLAN", "ROOFPLAN", "RCP", "MAP"})
VERTICAL_NOUNS = frozenset({"ELEVATION", "PROFILE", "ISOMETRIC", "AXONOMETRIC", "PERSPECTIVE"})
OTHER_NOUNS = frozenset({"SCHEDULE", "LEGEND", "NOTE", "KEYNOTE", "ABBREVIATION", "INDEX", "SYMBOL", "DIAGRAM",
                         "RISER", "TABLE"})
# The head noun phrase of a caption ends at its first preposition ("WALL SECTION @ DOOR").
HEAD_BREAK = re.compile(r"\s(?:@|AT|THRU|THROUGH|OF|FOR|ON|IN|TO|WITH|FROM|BETWEEN|ABOVE|BELOW|NEAR|-|–|—|\(|,)\s")
REFERENCE = re.compile(r"\b(?:see|refer|per|ref\.?|similar|sim\.?|match\s*line|typical\s+of)\b", re.I)
SCALE = re.compile(r"(?:\bSCALE\b|\d\s*(?:/\s*\d+)?\s*[\"”]\s*=\s*\d+\s*['’]|\bN\.?\s*T\.?\s*S\.?(?![A-Z])|NOT\s+TO\s+SCALE"
                   r"|\b1\s*:\s*\d+\b|\d+\s*[\"”]?\s*=\s*\d+\s*['’])", re.I)
SHEET_NUMBER = re.compile(r"^[A-Z]{1,4}\s*[-.]?\s*\d{1,3}(?:\.\d{1,3}){0,2}[A-Z]?$", re.I)


def title_family(text: str) -> tuple[str, str | None]:
    """Family from a caption's head noun: ``plan``, ``elevation``, ``other`` or ``ambiguous``.

    The last view noun before the first preposition decides.  DETAIL needs a PLAN
    or SECTION/ELEVATION modifier; SECTION is vertical unless it is a plan section.
    """
    cleaned = " " + re.sub(r"\s+", " ", str(text).upper()).strip(" .:") + " "
    head = HEAD_BREAK.split(cleaned, maxsplit=1)[0]
    nouns = [match.group(1) for match in NOUN.finditer(head)]
    if not nouns:
        return "ambiguous", None
    singular = [noun[:-1] if noun.endswith("S") and noun not in {"RCP"} and not noun.endswith("SS") else noun
                for noun in nouns]
    noun, modifiers = singular[-1], set(singular[:-1])
    if noun in PLAN_NOUNS:
        return "plan", noun
    if noun == "SECTION":
        plan_cut = bool(modifiers & PLAN_NOUNS) or " HORIZONTAL " in head
        return ("plan" if plan_cut else "elevation"), noun
    if noun in VERTICAL_NOUNS:
        return "elevation", noun
    if noun == "DETAIL":
        if modifiers & PLAN_NOUNS:
            return "plan", noun
        if modifiers & ({"SECTION"} | VERTICAL_NOUNS):
            return "elevation", noun
        return "ambiguous", noun
    if noun in OTHER_NOUNS:
        return "other", noun
    return "ambiguous", noun


def _text_lines(page: fitz.Page) -> list[dict[str, Any]]:
    """Native text lines in the display frame with size, weight and direction."""
    matrix = page.rotation_matrix
    turn = fitz.Matrix(matrix.a, matrix.b, matrix.c, matrix.d, 0, 0)
    lines = []
    blocks = page.get_text("dict", flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES).get("blocks", [])
    for block in blocks:
        for line in block.get("lines", []):
            spans = [span for span in line.get("spans", []) if span.get("text", "").strip()]
            if not spans:
                continue
            direction = fitz.Point(line.get("dir", (1, 0))) * turn
            lines.append({
                "text": " ".join(" ".join(span["text"] for span in spans).split()),
                "bbox": fitz.Rect(line["bbox"]) * matrix,
                "size": max(float(span.get("size") or 0) for span in spans),
                "bold": any("bold" in str(span.get("font", "")).lower() or int(span.get("flags", 0)) & 16
                            for span in spans),
                "horizontal": abs(direction.y) < .2 and direction.x > .8,
            })
    return lines


def _merge_runs(edges: list[tuple[float, float, float]], tol: float = .8,
                gap: float = 3.) -> list[tuple[float, float, float]]:
    """Join collinear pieces so split frame lines measure as one run."""
    runs: list[tuple[float, float, float]] = []
    for offset, start, end in sorted(edges, key=lambda e: (round(e[0] / tol), e[1])):
        if runs and abs(runs[-1][0] - offset) <= tol and start <= runs[-1][2] + gap:
            runs[-1] = (runs[-1][0], runs[-1][1], max(runs[-1][2], end))
        else:
            runs.append((offset, start, end))
    return runs


def _axis_segments(page: fitz.Page, minimum: float = 12.) -> tuple[list[tuple[float, float, float]],
                                                                   list[tuple[float, float, float]],
                                                                   list[fitz.Rect]]:
    """Axis-aligned stroke edges of at least ``minimum`` pt, plus large drawn rectangles.

    Edges are (x, y0, y1) verticals and (y, x0, x1) horizontals.  Quarter-turn page
    rotations keep edges axis-aligned, so the transform uses plain arithmetic after
    the cheap alignment test.
    """
    m = page.rotation_matrix
    a, b, c, d, e, f = m.a, m.b, m.c, m.d, m.e, m.f
    vertical: list[tuple[float, float, float]] = []
    horizontal: list[tuple[float, float, float]] = []
    rects: list[fitz.Rect] = []

    def frame(x0: float, y0: float, x1: float, y1: float) -> None:
        if abs(x1 - x0) >= 120 and abs(y1 - y0) >= 120:
            p1 = (a * x0 + c * y0 + e, b * x0 + d * y0 + f)
            p2 = (a * x1 + c * y1 + e, b * x1 + d * y1 + f)
            rects.append(fitz.Rect(min(p1[0], p2[0]), min(p1[1], p2[1]), max(p1[0], p2[0]), max(p1[1], p2[1])))

    def edge(x1: float, y1: float, x2: float, y2: float) -> None:
        if abs(x1 - x2) <= .6 and abs(y1 - y2) >= minimum or abs(y1 - y2) <= .6 and abs(x1 - x2) >= minimum:
            p1 = (a * x1 + c * y1 + e, b * x1 + d * y1 + f)
            p2 = (a * x2 + c * y2 + e, b * x2 + d * y2 + f)
            if abs(p1[0] - p2[0]) <= .6:
                vertical.append(((p1[0] + p2[0]) / 2, min(p1[1], p2[1]), max(p1[1], p2[1])))
            else:
                horizontal.append(((p1[1] + p2[1]) / 2, min(p1[0], p2[0]), max(p1[0], p2[0])))

    drawings = page.get_cdrawings() if hasattr(page, "get_cdrawings") else page.get_drawings()
    for drawing in drawings:
        for item in drawing.get("items", []):
            op = item[0]
            if op == "l":
                edge(item[1][0], item[1][1], item[2][0], item[2][1])
            elif op == "re":
                x0, y0, x1, y1 = tuple(item[1])[:4]
                frame(x0, y0, x1, y1)
                for corners in ((x0, y0, x1, y0), (x0, y1, x1, y1), (x0, y0, x0, y1), (x1, y0, x1, y1)):
                    edge(*corners)
            elif op == "qu":
                points = [tuple(point) for point in tuple(item[1])[:4]]
                order = (points[0], points[1], points[3], points[2])  # ul, ur, lr, ll
                xs, ys = [p[0] for p in points], [p[1] for p in points]
                if len({round(x, 1) for x in xs}) <= 2 and len({round(y, 1) for y in ys}) <= 2:
                    frame(min(xs), min(ys), max(xs), max(ys))
                for index in range(4):
                    edge(*order[index], *order[(index + 1) % 4])
    return _merge_runs(vertical), _merge_runs(horizontal), rects


def _sheet_number(lines: list[dict[str, Any]], width: float, height: float) -> dict[str, Any] | None:
    candidates = [line for line in lines if SHEET_NUMBER.match(line["text"].strip())
                  and (line["bbox"].x0 >= .6 * width or line["bbox"].y0 >= .75 * height)]
    return max(candidates, key=lambda line: (line["size"], line["bbox"].y1), default=None)


def _drawing_area(page: fitz.Page, lines: list[dict[str, Any]],
                  vertical: list[tuple[float, float, float]],
                  horizontal: list[tuple[float, float, float]]) -> tuple[fitz.Rect, list[fitz.Rect], list[str]]:
    """Sheet frame interior minus the title strip or title box holding the sheet number."""
    width, height = page.rect.width, page.rect.height
    notes: list[str] = []
    tall = [v for v in vertical if v[2] - v[1] >= FRAME_FRACTION * height and 3 < v[0] < width - 3]
    wide = [h for h in horizontal if h[2] - h[1] >= FRAME_FRACTION * width and 3 < h[0] < height - 3]
    # Inner lines of double borders; the innermost right/bottom line is often the
    # title strip's edge, which also belongs outside the drawing area.
    area = fitz.Rect(max((v[0] for v in tall if v[0] < .12 * width), default=0.),
                     max((h[0] for h in wide if h[0] < .12 * height), default=0.),
                     min((v[0] for v in tall if v[0] > .86 * width), default=width),
                     min((h[0] for h in wide if h[0] > .86 * height), default=height))
    excluded: list[fitz.Rect] = []
    sheet = _sheet_number(lines, width, height)
    if sheet is None:
        notes.append("sheet_number_not_found")
        return area, excluded, notes
    box = sheet["bbox"]
    if not area.intersects(box):
        return area, excluded, notes
    strips = [v[0] for v in vertical if v[2] - v[1] >= .85 * area.height and .55 * width <= v[0] <= box.x0 - 2]
    if strips:
        edge = max(strips) if min(strips) < .7 * width else min(strips)
        excluded.append(fitz.Rect(edge, area.y0, area.x1, area.y1))
        area.x1 = edge
        return area, excluded, notes
    bands = [h[0] for h in horizontal if h[2] - h[1] >= .85 * area.width and .7 * height <= h[0] <= box.y0 - 2]
    if bands:
        edge = max(bands)
        excluded.append(fitz.Rect(area.x0, edge, area.x1, area.y1))
        area.y1 = edge
        return area, excluded, notes
    # A partial-height box: a vertical edge reaching the frame bottom, capped by a
    # horizontal edge running to the frame's right side.
    for x, y0, y1 in sorted(vertical, key=lambda v: v[0]):
        if not (.45 * width <= x <= box.x0 - 2 and y1 >= area.y1 - 12 and y1 - y0 >= .15 * area.height
                and y0 <= box.y0):
            continue
        if any(abs(h[0] - y0) <= 3 and h[1] <= x + 3 and h[2] >= area.x1 - 12 for h in horizontal):
            excluded.append(fitz.Rect(x, y0, area.x1, area.y1))
            return area, excluded, notes
    notes.append("title_block_unresolved")
    return area, excluded, notes


def _scale_near(title: fitz.Rect, lines: list[dict[str, Any]], used: set[int]) -> dict[str, Any] | None:
    """A scale line directly under the title, or to its right in a title bar."""
    height = max(4., title.height)
    best = None
    for index, line in enumerate(lines):
        if index in used or not SCALE.search(line["text"]) or len(line["text"]) > 48:
            continue
        box = line["bbox"]
        below = 0 <= box.y0 - title.y1 <= 2.6 * height and box.x0 <= title.x1 and box.x1 >= title.x0 - 2 * height
        beside = (abs((box.y0 + box.y1) / 2 - (title.y0 + title.y1) / 2) <= 1.6 * height
                  and 0 <= box.x0 - title.x1 <= 12 * height)
        if below or beside:
            distance = (box.y0 - title.y1) if below else (box.x0 - title.x1) / 4
            if best is None or distance < best[0]:
                best = (distance, index, line)
    if best is None:
        return None
    used.add(best[1])
    return best[2]


def _titles(lines: list[dict[str, Any]], area: fitz.Rect, excluded: list[fitz.Rect]) -> list[dict[str, Any]]:
    """View captions (drawing anchors) and schedule/notes headings (other anchors)."""
    inside = [line for line in lines if line["horizontal"] and area.contains(line["bbox"])
              and not any(zone.intersects(line["bbox"]) for zone in excluded)]
    if not inside:
        return []
    sizes = sorted(line["size"] for line in inside)
    body = sizes[len(sizes) // 2]
    titles, used = [], set()
    order = sorted(range(len(inside)), key=lambda i: (inside[i]["bbox"].y0, inside[i]["bbox"].x0))
    for index in order:
        line = inside[index]
        text = line["text"].strip()
        if index in used or not 3 <= len(text) <= 90 or not re.search(r"[A-Za-z]{2}", text):
            continue
        if REFERENCE.search(text) or (SCALE.search(text) and not NOUN.search(text.upper())):
            continue
        box = fitz.Rect(line["bbox"])
        # A wrapped caption continues directly below at the same size (left-aligned or centred).
        for other_index in order:
            other = inside[other_index]
            ob = other["bbox"]
            if other_index == index or other_index in used:
                continue
            aligned = (abs(ob.x0 - box.x0) <= .8 * box.height
                       or (ob.x0 >= box.x0 - .8 * box.height and ob.x1 <= box.x1 + .8 * box.height))
            if (abs(other["size"] - line["size"]) <= .12 * line["size"] and aligned
                    and -.1 * box.height <= ob.y0 - box.y1 <= .7 * box.height and not SCALE.search(other["text"])
                    and not REFERENCE.search(other["text"])):
                text = f"{text} {other['text'].strip()}"
                box |= ob
                used.add(other_index)
                break
        family, noun = title_family(text)
        large = line["size"] >= max(6., TITLE_FONT_RATIO * body)
        if family == "other":
            if (large or line["bold"]) and len(text) <= 48:
                used.add(index)
                titles.append({"text": text[:240], "bbox": box, "size": line["size"], "family": "other",
                               "noun": noun, "scale_text": None, "scale_bbox": None, "anchor": "other"})
            continue
        if len(text.split()) > 8:
            continue  # sentences in notes mention PLAN/SECTION; captions are short
        scale = _scale_near(box, inside, used) if (large or family != "ambiguous") else None
        if scale is None and (not large or family == "ambiguous"):
            continue
        used.add(index)
        titles.append({"text": text[:240], "bbox": box, "size": line["size"], "family": family, "noun": noun,
                       "scale_text": scale["text"] if scale else None,
                       "scale_bbox": scale["bbox"] if scale else None, "anchor": "drawing"})
    return titles


def _barriers(vertical: list[tuple[float, float, float]], horizontal: list[tuple[float, float, float]],
              rects: list[fitz.Rect], titles: list[dict[str, Any]], page_rect: fitz.Rect
              ) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]]]:
    """Strokes that separate views rather than draw them.

    A drawn rectangle that holds a caption is a detail frame; sheet-border lines run
    nearly the full page.  Building outlines never hold their own caption, so
    drawing geometry is kept intact.
    """
    ups: list[tuple[float, float, float]] = []
    acrosses: list[tuple[float, float, float]] = []
    for rect in rects:
        if any(rect.contains(title["bbox"]) for title in titles) and rect.get_area() < .9 * page_rect.get_area():
            ups += [(rect.x0, rect.y0, rect.y1), (rect.x1, rect.y0, rect.y1)]
            acrosses += [(rect.y0, rect.x0, rect.x1), (rect.y1, rect.x0, rect.x1)]
    ups += [v for v in vertical if v[2] - v[1] >= FRAME_FRACTION * page_rect.height]
    acrosses += [h for h in horizontal if h[2] - h[1] >= FRAME_FRACTION * page_rect.width]
    return ups, acrosses


def _clusters(page: fitz.Page, area: fitz.Rect, excluded: list[fitz.Rect],
              barriers: tuple[list[tuple[float, float, float]], list[tuple[float, float, float]]],
              lines: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any], Any]:
    """Fine ink components grouped into view-scale clusters.

    Separator strokes (detail frames, sheet borders) are erased first because they
    join neighbouring views; drawing geometry is never erased.
    """
    zoom = RENDER_DPI / 72.
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False, colorspace=fitz.csGRAY, annots=False)
    gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    px = 72. / RENDER_DPI
    shape = gray.shape

    def cells(rect: fitz.Rect) -> tuple[slice, slice]:
        return (slice(max(0, int(rect.y0 / px)), min(shape[0], int(math.ceil(rect.y1 / px)))),
                slice(max(0, int(rect.x0 / px)), min(shape[1], int(math.ceil(rect.x1 / px)))))

    keep = np.zeros(shape, bool)
    keep[cells(area)] = True
    for zone in excluded:
        keep[cells(zone)] = False
    ink = (gray < INK_LEVEL) & keep
    barrier = np.zeros(shape, bool)
    for x, y0, y1 in barriers[0]:
        barrier[cells(fitz.Rect(x - 1.5, y0, x + 1.5, y1))] = True
    for y, x0, x1 in barriers[1]:
        barrier[cells(fitz.Rect(x0, y - 1.5, x1, y + 1.5))] = True
    solid = ink & ~barrier
    solid_u8 = solid.astype(np.uint8)

    def grow(gap: float) -> tuple[int, np.ndarray, np.ndarray, int]:
        radius = max(1, int(round(gap / 2 / px)))
        kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
        count, labels, boxes, _ = cv2.connectedComponentsWithStats(cv2.dilate(solid_u8, kernel), connectivity=8)
        return count, labels, boxes, radius

    fine_count, fine, fine_boxes, radius = grow(FINE_GAP_PT)
    _, coarse, _, _ = grow(VIEW_GAP_PT)
    text_mask = np.zeros(shape, bool)
    for line in lines:
        text_mask[cells(line["bbox"])] = True
    flat = np.flatnonzero(solid)
    fine_of_ink = fine.ravel()[flat]
    ink_counts = np.bincount(fine_of_ink, minlength=fine_count)
    text_counts = np.bincount(fine_of_ink, weights=text_mask.ravel()[flat], minlength=fine_count)
    labels_seen, first = np.unique(fine_of_ink, return_index=True)
    cluster_of = dict(zip(labels_seen.tolist(), coarse.ravel()[flat[first]].tolist()))
    components = []
    for label in labels_seen.tolist():
        if label == 0 or ink_counts[label] <= 0:
            continue
        x, y, w, h = (int(v) for v in fine_boxes[label][:4])
        # Dilated bounds shrink back by the kernel radius to the ink's own extent.
        x0, y0 = min(x + radius, x + w // 2), min(y + radius, y + h // 2)
        x1, y1 = max(x + w - radius, x0 + 1), max(y + h - radius, y0 + 1)
        components.append({"bbox": fitz.Rect(x0 * px, y0 * px, x1 * px, y1 * px), "cluster": int(cluster_of[label]),
                           "ink": float(ink_counts[label]) * px * px,
                           "text_fraction": float(text_counts[label] / ink_counts[label])})
    stats = {"render_dpi": RENDER_DPI, "components": len(components),
             "clusters": len({component["cluster"] for component in components})}
    return components, stats, (coarse, px)


def _label_at(labels: np.ndarray, px: float, rect: fitz.Rect) -> int:
    window = labels[max(0, int(rect.y0 / px)):int(math.ceil(rect.y1 / px)),
                    max(0, int(rect.x0 / px)):int(math.ceil(rect.x1 / px))]
    values = window[window > 0]
    return int(np.bincount(values).argmax()) if values.size else 0


def _gap(a: fitz.Rect, b: fitz.Rect) -> tuple[float, float]:
    return max(0., b.x0 - a.x1, a.x0 - b.x1), max(0., b.y0 - a.y1, a.y0 - b.y1)


def _below_cost(box: fitz.Rect, title: fitz.Rect) -> float | None:
    """Captions sit under their views: cost of ``title`` captioning ink at ``box``."""
    if title.y1 < box.y0 + .25 * box.height:
        return None
    dx, _ = _gap(box, title)
    return max(0., title.y0 - box.y1) + 1.5 * dx


def _substantial(component: dict[str, Any]) -> bool:
    return component["bbox"].get_area() >= MINOR_INK_PT2 and component["text_fraction"] < .6


def _assign(components: list[dict[str, Any]], titles: list[dict[str, Any]], labels: tuple[np.ndarray, float],
            reasons: list[str]) -> None:
    """Give each fine component a drawing title, an ``other`` heading, or nothing."""
    coarse, px = labels
    for title in titles:
        title["cluster"] = _label_at(coarse, px, title["bbox"])
    drawing = [i for i, t in enumerate(titles) if t["anchor"] == "drawing"]
    headings = [i for i, t in enumerate(titles) if t["anchor"] == "other"]
    by_cluster: dict[int, list[int]] = {}
    for index in drawing + headings:
        if titles[index]["cluster"]:
            by_cluster.setdefault(titles[index]["cluster"], []).append(index)
    for component in components:
        component["title"] = None
        owners = by_cluster.get(component["cluster"], [])
        if len(owners) == 1:
            component["title"] = owners[0]
        elif owners:
            costs = [(cost, index) for index in owners
                     if (cost := _below_cost(component["bbox"], titles[index]["bbox"])) is not None]
            if costs:
                component["title"] = min(costs)[1]
            else:
                component["title"] = min(owners, key=lambda i: sum(_gap(component["bbox"], titles[i]["bbox"])))
    # A cluster whose caption sits below a wider gap: attach the whole cluster to the
    # nearest caption underneath it, never across another titled cluster.
    clusters: dict[int, list[dict[str, Any]]] = {}
    for component in components:
        if component["title"] is None:
            clusters.setdefault(component["cluster"], []).append(component)
    titled = [c for c in components if c["title"] is not None and _substantial(c)]
    for members in clusters.values():
        box = fitz.Rect(members[0]["bbox"])
        for member in members[1:]:
            box |= member["bbox"]
        best = None
        for index in drawing:
            title = titles[index]["bbox"]
            reach = max(216., 8 * title.height)
            if not (-.25 * box.height <= title.y0 - box.y1 <= reach and box.x0 <= title.x1 + 96
                    and box.x1 >= title.x0 - 96):
                continue
            corridor = fitz.Rect(max(box.x0, title.x0 - 96), box.y1, min(box.x1, title.x1 + 96), title.y0)
            if any(c["title"] != index and c["bbox"].intersects(corridor) for c in titled):
                continue  # another view's drawing sits between this ink and the caption
            cost = _below_cost(box, title)
            if cost is not None and (best is None or cost < best[0]):
                best = (cost, index)
        if best is not None:
            for member in members:
                member["title"] = best[1]
                member["attached"] = True


def _overlap(a: fitz.Rect, b: fitz.Rect) -> float:
    shared = a & b
    return 0. if shared.is_empty else shared.get_area() / max(1e-6, min(a.get_area(), b.get_area()))


def split_native_views(page: fitz.Page, *, debug: bool = False) -> dict[str, Any]:
    """Return ``{"decision", "reasons", "regions", ...}`` for one page.

    ``confident`` plan/elevation regions may replace the vision reader;
    ``fallback`` pages must still use it.
    """
    reasons: list[str] = []
    result: dict[str, Any] = {"version": NATIVE_VIEWS_VERSION, "decision": "fallback", "reasons": reasons,
                              "regions": [], "diagnostics": {}}
    lines = _text_lines(page)
    if sum(len(line["text"]) for line in lines) < 20:
        result["reasons"] = ["no_native_text"]
        return result
    image_area = sum((fitz.Rect(info["bbox"]) * page.rotation_matrix & page.rect).get_area()
                     for info in page.get_image_info())
    if image_area >= .25 * page.rect.get_area():
        reasons.append("raster_content")
    vertical, horizontal, rects = _axis_segments(page)
    area, excluded, notes = _drawing_area(page, lines, vertical, horizontal)
    reasons.extend(note for note in notes if note == "title_block_unresolved")
    titles = _titles(lines, area, excluded)
    barriers = _barriers(vertical, horizontal, rects, titles, page.rect)
    components, stats, labels = _clusters(page, area, excluded, barriers, lines)
    _assign(components, titles, labels, reasons)
    regions = []
    for index, title in enumerate(titles):
        if title["anchor"] != "drawing":
            continue
        members = [c for c in components if c["title"] == index]
        box = fitz.Rect(title["bbox"])
        if title["scale_bbox"] is not None:
            box |= title["scale_bbox"]
        for member in members:
            box |= member["bbox"]
        if title["family"] == "ambiguous":
            reasons.append("ambiguous_family")
        if (not any(_substantial(member) for member in members)
                or box.get_area() < 4 * max(1., fitz.Rect(title["bbox"]).get_area())):
            reasons.append("title_without_drawing")
        regions.append({"family": title["family"], "title": title["text"], "bbox": box,
                        "caption": title["bbox"], "scale_text": title["scale_text"]})
    if any(c["title"] is None and _substantial(c) for c in components):
        reasons.append("unassigned_ink")
    # Schedules and notes are text; drawing-sized low-text ink under a notes heading
    # means the caption search failed, not that the drawing is a note.
    if any(c["title"] is not None and titles[c["title"]]["anchor"] == "other" and c["text_fraction"] < .3
           and c["bbox"].get_area() >= .05 * area.get_area() for c in components):
        reasons.append("drawing_under_heading")
    for region in regions:
        drawn = [c for c in components if c["title"] is not None and titles[c["title"]]["text"] == region["title"]
                 and _substantial(c) and c["bbox"].height >= 3 * region["caption"].height]
        if not drawn:
            reasons.append("title_without_drawing")
    if not regions and any(_substantial(c) for c in components):
        reasons.append("untitled_drawing")
    for i, left in enumerate(regions):
        for right in regions[i + 1:]:
            if _overlap(left["bbox"], right["bbox"]) > (.02 if left["family"] != right["family"] else .1):
                reasons.append("overlapping_views")
    regions.sort(key=lambda r: (round(r["bbox"].y0 / 36), r["bbox"].x0))
    result["regions"] = [{"id": f"view-{i + 1:03d}", "family": r["family"], "title": r["title"],
                          "source": "native_layout",
                          "bbox_pdf": [round(v, 3) for v in (fitz.Rect(r["bbox"]) + (-REGION_MARGIN_PT, -REGION_MARGIN_PT,
                                                                             REGION_MARGIN_PT, REGION_MARGIN_PT)) & area],
                          "caption_bbox_pdf": [round(v, 2) for v in r["caption"]], "scale_text": r["scale_text"]}
                         for i, r in enumerate(regions)]
    result["reasons"] = sorted(set(reasons))
    result["decision"] = "fallback" if reasons else "confident"
    result["diagnostics"] = {"drawing_area_pdf": [round(v, 2) for v in area],
                             "excluded_pdf": [[round(v, 2) for v in zone] for zone in excluded],
                             "titles": len(titles), "notes": notes, **stats}
    if debug:
        result["debug"] = {"titles": [{**t, "bbox": list(t["bbox"]),
                                       "scale_bbox": list(t["scale_bbox"]) if t["scale_bbox"] else None}
                                      for t in titles],
                           "components": [{**c, "bbox": list(c["bbox"])} for c in components],
                           "area": list(area), "excluded": [list(zone) for zone in excluded]}
    return result
