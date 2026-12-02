"""Written dimension strings and the dimension lines that carry them.

A dimension string states a real length; its dimension line, ticks, arrows and
extension lines show which drawn extent that length belongs to. Values come from
native PDF text and spans from native vector geometry, both in the rendered page
frame. Nothing is estimated from pixels: a string whose dimension line cannot be
read keeps its value but no span, and binds to a canopy only by its own words.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

import fitz
import numpy as np

from .drawing_marks import assign_view, page_lines, page_primitives

DIMENSIONS_VERSION = "dimension-strings-v1"
_PRIMES = str.maketrans({"’": "'", "′": "'", "´": "'", "″": '"', "”": '"', "“": '"'})
_UNICODE_FRACTIONS = {"½": " 1/2", "¼": " 1/4", "¾": " 3/4", "⅛": " 1/8", "⅜": " 3/8", "⅝": " 5/8", "⅞": " 7/8"}
FEET_INCHES = re.compile(r"(?<![\d./])(\d{1,3})\s*'\s*(?:-\s*)?(?:(\d{1,2})(?:\s+(\d{1,2})\s*/\s*(\d{1,2}))?\s*(?:\"|''))?")
INCHES_ONLY = re.compile(r"(?<![\d.'/])(\d{1,3})(?:\s+(\d{1,2})\s*/\s*(\d{1,2}))?\s*\"")
LEVEL_WORDS = re.compile(r"=|\b(?:EL|ELEV|ELEVATION)\b\.?\s*[:=+-]?\s*\d", re.I)
ROLE_WORDS = (
    ("projection", re.compile(r"\b(?:DEPTH|PROJ(?:ECTION)?|PROJECTS?)\b", re.I)),
    ("width", re.compile(r"\b(?:WIDTH|WIDE|LENGTH|LONG)\b", re.I)),
    ("fascia", re.compile(r"\bFASCIA\b", re.I)),
    ("clearance", re.compile(r"\b(?:CLR|CLEAR(?:ANCE)?|A\.?F\.?F\.?|U\.?\s*S\.?|UNDERSIDE|B\.?O\.?|HT\.?|HEIGHT)\b", re.I)),
)
CANOPY_WORDS = re.compile(r"\b(?:CANOP(?:Y|IES)|AWNINGS?|MARQUEE|SUNSHADES?|PERGOLA|TRELLIS)\b", re.I)
# Paper inches per real foot for common architectural and engineering scales.
STANDARD_SCALES = (1 / 32, 1 / 16, 3 / 32, 1 / 8, 3 / 16, 1 / 4, 3 / 8, 1 / 2, 3 / 4, 1.0, 1.5, 3.0, 6.0, 12.0,
                   1 / 10, 1 / 20, 1 / 30, 1 / 40, 1 / 50, 1 / 60, 1 / 100)


def _normalize(text: str) -> str:
    text = text.translate(_PRIMES)
    for glyph, value in _UNICODE_FRACTIONS.items():
        text = text.replace(glyph, value)
    return " ".join(text.split())


def parse_length_inches(text: str) -> tuple[float, re.Match] | None:
    """First architectural length in ``text``, in real inches."""
    text = _normalize(text)
    match = FEET_INCHES.search(text)
    if match:
        feet, inches, top, bottom = match.groups()
        value = 12 * int(feet) + (int(inches) if inches else 0)
        if top and bottom and int(bottom):
            value += int(top) / int(bottom)
        if inches is None or int(inches) < 12:
            return float(value), match
    match = INCHES_ONLY.search(text)
    if match:
        whole, top, bottom = match.groups()
        value = int(whole) + (int(top) / int(bottom) if top and bottom and int(bottom) else 0)
        return float(value), match
    return None


def classify_dimension_text(text: str) -> dict[str, Any] | None:
    parsed = parse_length_inches(text)
    if not parsed:
        return None
    value, match = parsed
    normalized = _normalize(text)
    rest = (normalized[:match.start()] + " " + normalized[match.end():]).strip()
    # Dimension strings carry at most a short qualifier; a sentence that happens
    # to contain a length is a note, e.g. "EXTEND 30" MIN. BEYOND EDGE".
    words = re.findall(r"[A-Z0-9.]+", rest.upper())
    if LEVEL_WORDS.search(normalized):
        kind = "level"
    elif len(words) > 3 and not CANOPY_WORDS.search(rest) or match.start() > 0 and not re.fullmatch(r"[(\[]?", normalized[:match.start()].strip()):
        kind = "note"
    else:
        kind = "span"
    role = next((name for name, pattern in ROLE_WORDS if pattern.search(rest)), None)
    return {"value_in": round(value, 3), "kind": kind, "role_hint": role, "note": rest,
            "mentions_canopy": bool(CANOPY_WORDS.search(rest)),
            "typical": bool(re.search(r"\bTYP\b\.?", rest, re.I))}


def snap_scale(paper_in_per_ft: float, tolerance: float = 0.025) -> float | None:
    best = min(STANDARD_SCALES, key=lambda scale: abs(scale - paper_in_per_ft) / scale)
    return best if abs(best - paper_in_per_ft) / best <= tolerance else None


class _Geometry:
    """Axis-aligned and diagonal stroke tables for fast local queries."""

    def __init__(self, segments: np.ndarray, fills: list[list[tuple[float, float]]] | None = None):
        self.fills = fills or []
        s = segments if len(segments) else np.zeros((0, 5))
        dx, dy = s[:, 2] - s[:, 0], s[:, 3] - s[:, 1]
        length = np.hypot(dx, dy)
        self.h = s[(np.abs(dy) <= 0.3) & (np.abs(dx) > 0.3)]
        self.v = s[(np.abs(dx) <= 0.3) & (np.abs(dy) > 0.3)]
        angle = np.degrees(np.arctan2(np.abs(dy), np.abs(dx)))
        tick = (length >= 1.5) & (length <= 12) & (angle >= 25) & (angle <= 65)
        self.ticks = s[tick]
        short = s[(length >= 2) & (length <= 16) & ~tick]
        # Arrowhead strokes, as their endpoints: an open arrowhead is two strokes
        # that share the tip, so a tip shows up as a repeated endpoint.
        self.short_ends = np.vstack([short[:, 0:2], short[:, 2:4]]) if len(short) else np.zeros((0, 2))
        self._axes: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def axis(self, axis: str) -> tuple[np.ndarray, np.ndarray]:
        """(lines along the axis, lines across it) in (along0, along1, offset) form."""
        if axis not in self._axes:
            along, across = (self.h, self.v) if axis == "h" else (self.v, self.h)
            a, b = (0, 1) if axis == "h" else (1, 0)
            self._axes[axis] = (
                np.column_stack([np.minimum(along[:, a], along[:, a + 2]), np.maximum(along[:, a], along[:, a + 2]),
                                 (along[:, b] + along[:, b + 2]) / 2]),
                np.column_stack([np.minimum(across[:, b], across[:, b + 2]), np.maximum(across[:, b], across[:, b + 2]),
                                 (across[:, a] + across[:, a + 2]) / 2]))
        return self._axes[axis]


def _markers(geometry: _Geometry, axis: str, offset: float, lo: float, hi: float) -> list[dict[str, Any]]:
    """Candidate span terminators on a dimension line.

    Ticks and arrowheads are dimension symbols and terminate a span on their
    own. A perpendicular line that ends on (or just past) the dimension line is
    only an extension line candidate: walls and other linework can cross a
    dimension line too, so extensions alone need corroboration by the caller.
    """
    found: list[dict[str, Any]] = []
    t = geometry.ticks
    if len(t):
        # A tick terminates the span where it crosses the dimension line, which
        # is not its midpoint when the tick is drawn as two half strokes.
        a0, a1 = (t[:, 0], t[:, 2]) if axis == "h" else (t[:, 1], t[:, 3])
        c0, c1 = (t[:, 1], t[:, 3]) if axis == "h" else (t[:, 0], t[:, 2])
        reaches = (np.minimum(c0, c1) <= offset + 0.6) & (np.maximum(c0, c1) >= offset - 0.6)
        with np.errstate(divide="ignore", invalid="ignore"):
            share = np.clip((offset - c0) / (c1 - c0), 0.0, 1.0)
        crossing = a0 + share * (a1 - a0)
        keep = reaches & (crossing >= lo) & (crossing <= hi)
        found += [{"at": float(v), "kind": "tick"} for v in crossing[keep]]
    _, across = geometry.axis(axis)
    if len(across):
        length = across[:, 1] - across[:, 0]
        ends_on_line = (np.abs(across[:, 0] - offset) <= 1.5) | (np.abs(across[:, 1] - offset) <= 1.5)
        overshoot = (across[:, 0] < offset - 1.5) & (across[:, 1] > offset + 1.5) & (np.minimum(offset - across[:, 0], across[:, 1] - offset) <= 12)
        keep = (ends_on_line | overshoot) & (length >= 3) & (across[:, 2] >= lo) & (across[:, 2] <= hi)
        found += [{"at": float(v), "kind": "extension", "length": round(float(l), 1)}
                  for v, l in zip(across[keep, 2], length[keep])]
    ends = geometry.short_ends
    if len(ends):
        # Open arrowhead: two short strokes meeting at a tip on the line.
        along, across_value = (ends[:, 0], ends[:, 1]) if axis == "h" else (ends[:, 1], ends[:, 0])
        keep = (np.abs(across_value - offset) <= 0.8) & (along >= lo) & (along <= hi)
        if keep.any():
            values, counts = np.unique(np.round(along[keep] * 2) / 2, return_counts=True)
            found += [{"at": float(v), "kind": "arrow"} for v in values[counts >= 2]]
    for shape in geometry.fills:
        # Filled arrowhead: a small solid shape with one vertex on the line.
        for px, py in shape:
            along, across_value = (px, py) if axis == "h" else (py, px)
            if abs(across_value - offset) <= 0.8 and lo <= along <= hi:
                spread = [abs((qy if axis == "h" else qx) - offset) for qx, qy in shape]
                if max(spread) >= 0.8:
                    found.append({"at": float(along), "kind": "arrow"})
                    break
    found.sort(key=lambda marker: marker["at"])
    merged: list[dict[str, Any]] = []
    rank = {"tick": 0, "arrow": 0, "extension": 1}
    for marker in found:
        if merged and marker["at"] - merged[-1]["at"] <= 1.0:
            if rank[marker["kind"]] < rank[merged[-1]["kind"]]:
                merged[-1] = {**marker, "at": merged[-1]["at"]}
            continue
        merged.append(marker)
    return merged


def _coverage(lines: np.ndarray, offset: float, lo: float, hi: float, gap: tuple[float, float] | None = None) -> float:
    """Share of [lo, hi] that the dimension line covers, ignoring the text gap."""
    if not len(lines) or hi <= lo:
        return 0.0
    sel = lines[(np.abs(lines[:, 2] - offset) <= 0.4) & (lines[:, 1] >= lo) & (lines[:, 0] <= hi)]
    covered, reach = 0.0, lo
    for a, b in sorted(zip(np.maximum(sel[:, 0], lo), np.minimum(sel[:, 1], hi))):
        if b <= reach:
            continue
        covered += b - max(a, reach)
        reach = b
    total = hi - lo
    if gap:
        hole = max(0.0, min(hi, gap[1]) - max(lo, gap[0]))
        covered_in_hole = 0.0
        for a, b in zip(np.maximum(sel[:, 0], max(lo, gap[0])), np.minimum(sel[:, 1], min(hi, gap[1]))):
            covered_in_hole = max(covered_in_hole, float(b - a))
        total -= hole
        covered -= min(hole, covered_in_hole)
    return covered / total if total > 0 else 0.0


def locate_dimension_line(geometry: _Geometry, text_box: list[float], direction: list[float]) -> dict[str, Any] | None:
    """The dimension line under/beside a string and the span its terminators bound.

    A span is accepted when the nearest terminators on either side of the text
    are dimension symbols (ticks/arrows) joined by a drawn line, or matching
    extension lines joined by a nearly unbroken line. Otherwise the string keeps
    its value without a span rather than inheriting unrelated linework.
    """
    x0, y0, x1, y1 = text_box
    axis = "h" if abs(direction[0]) >= abs(direction[1]) else "v"
    if axis == "h":
        center, lo_t, hi_t, near_lo, near_hi, size = (x0 + x1) / 2, x0, x1, y0, y1, y1 - y0
    else:
        center, lo_t, hi_t, near_lo, near_hi, size = (y0 + y1) / 2, y0, y1, x0, x1, x1 - x0
    lines, _ = geometry.axis(axis)
    if not len(lines):
        return None
    window = (lines[:, 2] >= near_lo - 1.2 * size) & (lines[:, 2] <= near_hi + 1.2 * size)
    window &= (lines[:, 1] >= lo_t - 3 * size) & (lines[:, 0] <= hi_t + 3 * size)
    best = None
    for offset in sorted({round(float(v) * 4) / 4 for v in lines[window, 2]}):
        markers = _markers(geometry, axis, offset, lo_t - 2500, hi_t + 2500)
        strong = [m for m in markers if m["kind"] != "extension"]
        gap = (lo_t, hi_t)
        result = None
        before = [m for m in strong if m["at"] <= center - 0.5]
        after = [m for m in strong if m["at"] >= center + 0.5]
        if before and after:
            a, b = before[-1], after[0]
            coverage = _coverage(lines, offset, a["at"], b["at"], gap)
            if coverage >= 0.6:
                result = (a, b, coverage, "symbols")
        if result is None:
            before = [m for m in markers if m["at"] <= center - 0.5]
            after = [m for m in markers if m["at"] >= center + 0.5]
            if before and after and before[-1]["kind"] == after[0]["kind"] == "extension":
                a, b = before[-1], after[0]
                similar = abs(a["length"] - b["length"]) <= 0.15 * max(a["length"], b["length"])
                coverage = _coverage(lines, offset, a["at"], b["at"], gap)
                if similar and coverage >= 0.9:
                    result = (a, b, coverage, "extensions")
        if result is None:
            continue
        a, b, coverage, basis = result
        distance = 0.0 if near_lo - 1 <= offset <= near_hi + 1 else min(abs(offset - near_lo), abs(offset - near_hi))
        score = (basis == "symbols", -distance, coverage)
        if best is None or score > best[0]:
            best = (score, {"axis": axis, "line_offset": round(offset, 2), "span": [round(a["at"], 2), round(b["at"], 2)],
                            "span_pt": round(b["at"] - a["at"], 2), "terminators": sorted({a["kind"], b["kind"]}),
                            "basis": basis, "line_coverage": round(coverage, 3)})
    return best[1] if best else None


def extract_dimensions(page: fitz.Page, *, marks: dict[str, Any] | None = None,
                       primitives: dict[str, Any] | None = None,
                       lines: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Every native dimension/level string on a page, with its span when readable."""
    primitives = primitives or page_primitives(page)
    geometry = _Geometry(primitives["segments"], primitives.get("fills"))
    records = []
    for line in lines if lines is not None else page_lines(page):
        parsed = classify_dimension_text(line["text"])
        if not parsed:
            continue
        record = {"text": line["text"], "bbox": [round(v, 2) for v in line["bbox"]], **parsed,
                  "text_axis": "h" if abs(line["dir"][0]) >= abs(line["dir"][1]) else "v"}
        if parsed["kind"] == "span":
            located = locate_dimension_line(geometry, line["bbox"], line["dir"])
            if located:
                record.update(located)
                scale = located["span_pt"] / (6 * parsed["value_in"]) if parsed["value_in"] > 0 else 0
                record["paper_in_per_ft"] = round(scale, 5)
                record["standard_scale"] = snap_scale(scale) if scale > 0 else None
        if marks is not None:
            view = assign_view(line["bbox"], marks)
            if view:
                record["view"] = view.get("title")
        records.append(record)
    return records


def view_scales(dimensions: list[dict[str, Any]], marks: dict[str, Any] | None = None) -> dict[str, Any]:
    """Consensus drawing scale per view from its own dimensioned spans.

    A printed scale caption is kept beside the measured consensus; when they
    disagree the view is flagged instead of trusting either one silently.
    """
    votes: dict[str, Counter] = {}
    for record in dimensions:
        if record.get("standard_scale") and record.get("view"):
            votes.setdefault(record["view"], Counter())[record["standard_scale"]] += 1
    printed = {t["title"]: (t.get("scale") or {}) for t in (marks or {}).get("view_titles") or []}
    scales = {}
    for view in set(votes) | set(printed):
        counter = votes.get(view) or Counter()
        total = sum(counter.values())
        measured, count = counter.most_common(1)[0] if counter else (None, 0)
        caption = printed.get(view) or {}
        caption_scale = caption.get("paper_in_per_ft")
        agreed = bool(measured and caption_scale and abs(measured - caption_scale) / caption_scale <= 0.025)
        strong = bool(measured) and count >= 3 and count / total >= 0.75
        if agreed:
            scale = caption_scale
        elif measured and caption_scale:
            scale = measured if strong else None  # printed and drawn scales disagree
        elif caption_scale:
            scale = caption_scale
        elif caption.get("nts"):
            scale = measured if strong else None
        else:
            scale = measured if measured and count >= 2 and count / total >= 0.6 else None
        scales[view] = {"paper_in_per_ft": scale, "measured": measured, "votes": count, "dimensions": total,
                        "caption": caption_scale, "caption_agrees": agreed, "nts": bool(caption.get("nts"))}
    return scales


def bind_dimensions(bbox: list[float], family: str, dimensions: list[dict[str, Any]], *,
                    view: str | None = None, others: list[list[float]] | None = None,
                    reach: float = 320.0) -> dict[str, Any]:
    """Dimension strings whose spans match a canopy's drawn extent.

    ``family`` is ``plan``, ``elevation`` or ``section``. A span matches when both
    of its terminators line up with the canopy's edges on that axis. When another
    canopy on the sheet lines up equally well, the string is left unbound.
    """
    x0, y0, x1, y1 = bbox
    others = [box for box in others or [] if box != bbox]
    bound: dict[str, dict[str, Any]] = {}
    evidence = []
    for record in dimensions:
        if record.get("kind") != "span" or (view is not None and record.get("view") not in (None, view)):
            continue
        if "span" not in record:
            item = _labelled_without_span(record, bbox, others)
            if item:
                evidence.append(item)
                bound.setdefault(item["role"], item)
            continue
        a, b = record["span"]
        axis, offset = record["axis"], record["line_offset"]
        lo, hi, near_lo, near_hi = (x0, x1, y0, y1) if axis == "h" else (y0, y1, x0, x1)
        # A string that names the canopy may be drawn to a face the box does not
        # quite reach (wall face, fascia edge); allow it a wider edge tolerance.
        tolerance = max(6.0, 0.08 * (hi - lo)) if record.get("mentions_canopy") else max(3.0, 0.04 * (hi - lo))
        if abs(a - lo) > tolerance or abs(b - hi) > tolerance:
            continue
        distance = 0.0 if near_lo <= offset <= near_hi else min(abs(offset - near_lo), abs(offset - near_hi))
        if distance > reach:
            continue
        rivals = [box for box in others
                  if abs(a - (box[0] if axis == "h" else box[1])) <= tolerance
                  and abs(b - (box[2] if axis == "h" else box[3])) <= tolerance]
        if any((0.0 if (box[1] if axis == "h" else box[0]) <= offset <= (box[3] if axis == "h" else box[2])
                else min(abs(offset - (box[1] if axis == "h" else box[0])), abs(offset - (box[3] if axis == "h" else box[2]))))
               <= distance for box in rivals):
            continue
        role = record.get("role_hint") or _default_role(family, axis, bbox, record["value_in"])
        if role is None:
            continue
        item = {"role": role, "inches": record["value_in"], "text": record["text"], "axis": axis,
                "span_pdf": record["span"], "line_offset": offset, "distance_pt": round(distance, 2),
                "source": "dimension_string", "standard_scale": record.get("standard_scale")}
        evidence.append(item)
        if role not in bound or distance < bound[role]["distance_pt"]:
            bound[role] = item
    return {"version": DIMENSIONS_VERSION, "values": bound, "evidence": evidence}


def _labelled_without_span(record: dict[str, Any], bbox: list[float], others: list[list[float]],
                           reach: float = 90.0) -> dict[str, Any] | None:
    """A canopy-naming string whose dimension line is unreadable binds by proximity.

    Only the nearest canopy within ``reach`` qualifies, and only when no other
    canopy on the sheet is as close; the value is marked as unverified by a span.
    """
    if not record.get("mentions_canopy"):
        return None
    role = record.get("role_hint") or ("fascia" if record.get("text_axis") == "v" and record["value_in"] <= 48 else None)
    if role is None:
        return None
    distance = _box_distance(record["bbox"], bbox)
    if distance > reach or any(_box_distance(record["bbox"], box) <= distance for box in others):
        return None
    return {"role": role, "inches": record["value_in"], "text": record["text"], "axis": record.get("text_axis"),
            "distance_pt": round(distance, 2), "source": "dimension_label", "span_verified": False}


def _box_distance(a: list[float], b: list[float]) -> float:
    dx = max(0.0, a[0] - b[2], b[0] - a[2])
    dy = max(0.0, a[1] - b[3], b[1] - a[3])
    return math.hypot(dx, dy)


def _default_role(family: str, axis: str, bbox: list[float], value_in: float) -> str | None:
    x0, y0, x1, y1 = bbox
    long_axis = "h" if (x1 - x0) >= (y1 - y0) else "v"
    if family == "plan":
        return "width" if axis == long_axis else "projection"
    if family == "section":
        return "projection" if axis == "h" else "fascia" if value_in <= 48 else None
    if axis == "h":
        return "width"
    return "fascia" if value_in <= 48 else None


def labelled_canopy_dimensions(dimensions: list[dict[str, Any]], view: str | None = None) -> list[dict[str, Any]]:
    """Strings such as ``4'-0" CANOPY DEPTH`` that name their canopy dimension."""
    return [record for record in dimensions
            if record.get("mentions_canopy") and record.get("role_hint") and record.get("kind") == "span"
            and (view is None or record.get("view") in (None, view))]


def measured_extent(bbox: list[float], family: str, scale_paper_in_per_ft: float | None) -> dict[str, Any]:
    """Box-edge lengths in real inches (the fallback VECTRIM uses today)."""
    if not scale_paper_in_per_ft:
        return {}
    x0, y0, x1, y1 = bbox
    per_inch = 6 * scale_paper_in_per_ft
    horizontal, vertical = (x1 - x0) / per_inch, (y1 - y0) / per_inch
    if family == "plan":
        width, depth = max(horizontal, vertical), min(horizontal, vertical)
        return {"width": round(width, 1), "projection": round(depth, 1)}
    if family == "section":
        return {"projection": round(horizontal, 1)}
    return {"width": round(horizontal, 1)}


def format_feet_inches(inches: float) -> str:
    feet = int(inches // 12)
    rest = inches - 12 * feet
    whole = math.floor(rest + 1e-6)
    fraction = rest - whole
    eighths = round(fraction * 8)
    if eighths == 8:
        whole, eighths = whole + 1, 0
    if whole == 12:
        feet, whole = feet + 1, 0
    text = f"{feet}'-{whole}"
    if eighths:
        g = math.gcd(eighths, 8)
        text += f" {eighths // g}/{8 // g}"
    return text + '"'
