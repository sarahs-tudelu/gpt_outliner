"""Complete predicted canopy footprints from native drawing boundaries.

Vectors refine an existing graphic proposal; they never discover a canopy or
establish its identity. Coordinates are rendered-page PDF points throughout.

A canopy in elevation or plan is drawn as two long parallel edges closed by two
end caps, usually with slats, hatching or joists inside. The matcher therefore
looks for that boundary near the detector's box and ignores interior linework;
it never builds the outline from enclosed faces.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from math import hypot
from typing import Any

import fitz
from shapely.geometry import Polygon, box
from shapely.ops import unary_union
from shapely.strtree import STRtree

from .coordinates import bbox_from_polygon, pdf_to_px_bbox, rect_polygon

VERSION = "native-vector-bracket-v2"
MEASURED_ROLES = {"deck", "outline", "slat"}
AXIS_TOL = .3       # an edge is axis-aligned when its endpoints differ by less than this (pt)
EDGE_CLUSTER = .4   # parallel edges within this distance are one drawn edge (pt); never chained
# Tuned on held-out detector boxes and human boxes (.codex-tmp/vector-bracket-20261008).
BRACKET = dict(
    extend=1.5,       # long edges are read this many seed lengths beyond each end
    band_abs=4.0, band_rel=.6,  # long-edge search band around each seed side (pt, x thickness)
    min_cov=.6,       # a long edge must cover this share of the seed's length
    gap=1.0,          # dash/joint gaps bridged when measuring coverage (pt)
    thick_lo=.5, thick_hi=2.0, min_thick=1.0,
    w_edge_dist=.5, top_pairs=6,
    cap_cov=.7,       # an end cap must span this share of the thickness
    term_tol=1.5,     # a long edge "stops" at a cap within max(this, 0.3 x thickness)
    inside=.35, reach=1.5,      # end search range: inside / beyond the seed end, x seed length
    near_abs=3.0, near_rel=.05,  # a cap this close to the seed end is taken as the end
    w_far=.4, ambiguity=.05, square_ratio=1.6,
)
# Accept a bracket only on strong evidence. Plan canopies are projections whose
# edges coincide with walls and grid lines, so they also need a corner at both ends.
BRACKET_GATES = {
    "elevation": dict(min_span=.9, max_edge_dist=.3, min_corners=0),
    "plan": dict(min_span=.9, max_edge_dist=.3, min_corners=2),
}


def extract_vectors(page: fitz.Page) -> dict[str, Any]:
    """Read subpaths, including MuPDF closePath flags, quads and cubic curves.

    Short edges are retained separately from the support classifier's 5pt lines.
    A disconnected subpath must never be joined to the previous path. Unstroked
    visible fills (solid canopy bars) contribute their axis-aligned edges as
    ``fill_edges`` ([x1, y1, x2, y2]); they never enter the stroked line lists.
    """
    lines, shape_lines, paths, fill_edges = [], [], [], []
    raw = short = 0
    drawings = page.get_cdrawings() if hasattr(page, "get_cdrawings") else page.get_drawings()
    for drawing in drawings:
        width = float(drawing.get("width") or 0.0)
        stroked = "s" in str(drawing.get("type") or "s")
        fill = drawing.get("fill")
        if not stroked and (fill is None or all(c >= .98 for c in fill)):
            continue
        current = []

        def segment(a, b, source="vector"):
            nonlocal raw, short
            length = hypot(b[0] - a[0], b[1] - a[1])
            if not stroked:
                if length >= .25 and (abs(a[0] - b[0]) < AXIS_TOL or abs(a[1] - b[1]) < AXIS_TOL):
                    fill_edges.append([a[0], a[1], b[0], b[1]])
                return
            if length < .01:
                return
            raw += 1
            record = dict(x1=a[0], y1=a[1], x2=b[0], y2=b[1], width=width,
                          length=length, source=source)
            if length >= .25:
                shape_lines.append(record)
            if length >= 5 and source != "vector_curve":
                lines.append(record)
            elif length < 5:
                short += 1

        def finish(close=False, source="vector_path"):
            nonlocal current
            if len(current) >= 3:
                if close and current[-1] != current[0]:
                    segment(current[-1], current[0])
                    current.append(current[0])
                elif not stroked and current[-1] != current[0]:
                    segment(current[-1], current[0])  # a fill is implicitly closed
                if hypot(current[-1][0] - current[0][0], current[-1][1] - current[0][1]) < .01:
                    points = [list(p) for p in current]
                    paths.append(dict(points=points, bbox=bbox_from_polygon(points),
                                      stroke_width=width, filled=fill is not None, source=source))
            current = []

        for item in drawing.get("items", []):
            op = item[0]
            if op in {"re", "qu"}:
                finish()
                if op == "re":
                    r = fitz.Rect(item[1])
                    points = [(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)]
                else:
                    q = fitz.Quad(item[1])
                    points = [tuple(p) for p in (q.ul, q.ur, q.lr, q.ll)]
                current = [*points, points[0]]
                for a, b in zip(current, current[1:]):
                    segment(a, b, "vector_rect" if op == "re" else "vector_quad")
                finish(source="vector_rect" if op == "re" else "vector_quad")
            elif op in {"l", "c"}:
                points = [tuple(map(float, p)) for p in item[1:]]
                if current and hypot(current[-1][0] - points[0][0], current[-1][1] - points[0][1]) > .01:
                    finish()
                if not current:
                    current = [points[0]]
                if op == "c":
                    # Sample the curve itself, never its off-curve control polygon.
                    a, b, c, d = points
                    points = [tuple((1-t)**3*a[j] + 3*(1-t)**2*t*b[j] + 3*(1-t)*t*t*c[j] + t**3*d[j]
                                    for j in (0, 1)) for t in (i / 24 for i in range(25))]
                for a, b in zip(points, points[1:]):
                    segment(a, b, "vector_curve" if op == "c" else "vector")
                    current.append(b)
            elif op == "h":
                finish(close=True)
        finish(close=bool(drawing.get("closePath")))
    return {"lines": lines, "shape_lines": shape_lines, "closed_paths": paths, "fill_edges": fill_edges,
            "vector_line_count_raw": raw, "vector_short_lines_skipped": short}


def _polygon(points):
    if not points or len(points) < 3:
        return None
    p = Polygon(points)
    return p if p.is_valid and not p.is_empty and p.area >= 4 else None


def _merge(intervals, gap=0.0):
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def _covered(intervals, a, b):
    """Length of [a, b] covered by merged intervals."""
    if b <= a:
        return 0.0
    return sum(max(0.0, min(b, y) - max(a, x)) for x, y in intervals if y > a and x < b)


def _stops_at(intervals, x, tol):
    return any(abs(a - x) <= tol or abs(b - x) <= tol for a, b in intervals)


def _box_iou(a, b):
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class EdgeIndex:
    """Axis-aligned native edges (strokes and visible fills), keyed by their fixed coordinate."""

    def __init__(self, segments):
        rows = {True: [], False: []}
        for x1, y1, x2, y2 in segments:
            if abs(y1 - y2) < AXIS_TOL and abs(x2 - x1) >= AXIS_TOL:
                rows[True].append(((y1 + y2) / 2, min(x1, x2), max(x1, x2)))
            elif abs(x1 - x2) < AXIS_TOL and abs(y2 - y1) >= AXIS_TOL:
                rows[False].append(((x1 + x2) / 2, min(y1, y2), max(y1, y2)))
        for side in rows.values():
            side.sort()
        self._rows = rows
        self._keys = {side: [row[0] for row in rows[side]] for side in rows}

    def __bool__(self):
        return bool(self._rows[True] or self._rows[False])

    def edges(self, horizontal, lo, hi, span_lo, span_hi, gap):
        """Edges with fixed coordinate in [lo, hi], clipped to [span_lo, span_hi].

        Each edge merges the segments within EDGE_CLUSTER of its first segment.
        Clusters never chain: dense hatching (brick coursing every point) must
        not smear into one continuous edge running past a canopy's end.
        """
        rows, keys = self._rows[horizontal], self._keys[horizontal]
        groups = []
        for c, a, b in rows[bisect_left(keys, lo):bisect_right(keys, hi)]:
            if b <= span_lo or a >= span_hi:
                continue
            if groups and c - groups[-1][0][0] <= EDGE_CLUSTER:
                groups[-1].append((c, a, b))
            else:
                groups.append([(c, a, b)])
        return [(sum(r[0] for r in group) / len(group),
                 _merge([(max(a, span_lo), min(b, span_hi)) for _, a, b in group], gap)) for group in groups]


def _pick_end(index, horizontal, yt, yb, top, bottom, seed_end, outward, length, p):
    """Nearest evidence first: a cap at the detector's end is the end; otherwise the
    nearest corner (a cap where a long edge stops) within reach; otherwise the
    detector's end stands. Plain caps further away are mullions and seams."""
    thick = yb - yt
    tol = max(p["term_tol"], .3 * thick)
    lo, hi = sorted((seed_end - outward * p["inside"] * length, seed_end + outward * p["reach"] * length))
    caps = []
    for cx, iv in index.edges(not horizontal, lo, hi, yt - .5, yb + .5, p["gap"]):
        if _covered(iv, yt, yb) < p["cap_cov"] * thick:
            continue
        stops = _stops_at(top, cx, tol) + _stops_at(bottom, cx, tol)
        caps.append((abs(cx - seed_end), -stops, cx, stops))
    near = max(p["near_abs"], p["near_rel"] * length)
    close = sorted(cap for cap in caps if cap[0] <= near)
    if close:
        return 0.0, close[0][2], "corner" if close[0][3] else "cap"
    corners = sorted(cap for cap in caps if cap[3])
    if corners:
        return -p["w_far"] * corners[0][0] / length, corners[0][2], "far_corner"
    return 0.0, seed_end, "detector"


def _closed_end_inside(index, horizontal, yt, yb, top, bottom, xs, xe, p):
    """Both long edges stopping at a cap inside the span means two shapes, not one."""
    thick = yb - yt
    tol = max(p["term_tol"], .3 * thick)
    return any(_covered(iv, yt, yb) >= p["cap_cov"] * thick and _stops_at(top, cx, tol) and _stops_at(bottom, cx, tol)
               for cx, iv in index.edges(not horizontal, xs + 2 * tol, xe - 2 * tol, yt - .5, yb + .5, p["gap"]))


def _bracket(index, seed, horizontal, p):
    """Rectangles bounded by two long edges near the seed sides and caps near its ends.

    Coordinates are transposed for vertical seeds so x is always the long axis."""
    x0, y0, x1, y1 = seed if horizontal else (seed[1], seed[0], seed[3], seed[2])
    length, thick = x1 - x0, y1 - y0
    ext = p["extend"] * length + 20
    band = max(p["band_abs"], p["band_rel"] * thick)
    sides = []
    for c, iv in index.edges(horizontal, y0 - band, y1 + band, x0 - ext, x1 + ext, p["gap"]):
        coverage = _covered(iv, x0, x1) / length
        if coverage >= p["min_cov"]:
            sides.append((c, iv, coverage))
    pairs = []
    for i, (yt, top, ct) in enumerate(sides):
        for yb, bottom, cb in sides[i + 1:]:
            if not max(p["min_thick"], p["thick_lo"] * thick) <= yb - yt <= p["thick_hi"] * thick + 2:
                continue
            distance = (abs(yt - y0) + abs(yb - y1)) / max(thick, 1.0)
            pairs.append(((ct + cb) / 2 - p["w_edge_dist"] * distance, yt, top, yb, bottom, distance))
    if not pairs:
        return [], "no_long_edges"
    pairs.sort(key=lambda row: -row[0])
    rows, split = [], False
    for base, yt, top, yb, bottom, distance in pairs[:p["top_pairs"]]:
        s0, xs, end0 = _pick_end(index, horizontal, yt, yb, top, bottom, x0, -1, length, p)
        s1, xe, end1 = _pick_end(index, horizontal, yt, yb, top, bottom, x1, +1, length, p)
        # Two long edges with no drawn end at all are walls, not an outline.
        if xe - xs < .3 * length or end0 == end1 == "detector":
            continue
        span = (_covered(top, xs, xe) + _covered(bottom, xs, xe)) / (2 * (xe - xs))
        if span < p["min_cov"]:
            continue
        if _closed_end_inside(index, horizontal, yt, yb, top, bottom, xs, xe, p):
            split = True
            continue
        rect = (xs, yt, xe, yb) if horizontal else (yt, xs, yb, xe)
        rows.append((base + s0 + s1, rect, (end0, end1), {"span": span, "edge_dist": distance}))
    if not rows:
        return [], "ambiguous_boundaries" if split else "no_end_caps"
    return rows, None


def bracket_match(index, seed, params=None, family=None):
    """Return ((score, bbox, end_evidence), None) or (None, reason) for a seed bbox."""
    p = {**BRACKET, **(params or {})}
    gate = BRACKET_GATES.get(family, BRACKET_GATES["plan"])
    x0, y0, x1, y1 = seed
    w, h = x1 - x0, y1 - y0
    if w <= 0 or h <= 0:
        return None, "empty_seed"
    orientations = [w >= h] if max(w, h) / min(w, h) >= p["square_ratio"] else [True, False]
    rows, reasons = [], []
    for horizontal in orientations:
        found, reason = _bracket(index, seed, horizontal, p)
        rows.extend(found)
        reasons.append(reason)
    if not rows:
        return None, "ambiguous_boundaries" if "ambiguous_boundaries" in reasons else reasons[0]
    rows.sort(key=lambda row: -row[0])
    best = rows[0]
    rival = next((row for row in rows[1:] if _box_iou(best[1], row[1]) < .8), None)
    if rival is not None and best[0] - rival[0] < p["ambiguity"]:
        return None, "ambiguous_boundaries"
    corners = sum(end in ("corner", "far_corner") for end in best[2])
    if best[3]["span"] < gate["min_span"] or best[3]["edge_dist"] > gate["max_edge_dist"] or corners < gate["min_corners"]:
        return None, "weak_boundary"
    return best[:3], None


class VectorBoundaries:
    def __init__(self, bundle):
        self.paths = []
        for path in bundle.get("closed_paths") or []:
            p = _polygon(path.get("points"))
            if p is not None:
                self.paths.append(p)
        self.path_tree = STRtree(self.paths)
        segments = [(l["x1"], l["y1"], l["x2"], l["y2"]) for l in bundle.get("shape_lines", bundle.get("lines", []))]
        segments += [tuple(edge) for edge in bundle.get("fill_edges") or []]
        self.edges = EdgeIndex(segments)

    def match(self, seed, region=None, family=None):
        """(score, polygon, method, end_evidence) or (None, reason).

        The bracket gives the rectangle; a single closed PDF subpath that agrees
        with it supplies the exact (possibly non-rectangular) outline. A closed
        subpath alone is used only when no bracket is found."""
        rect, reason = bracket_match(self.edges, seed.bounds, family=family) if self.edges else (None, "no_closed_boundary")
        if rect and region and not box(*region).buffer(1).covers(box(*rect[1])):
            rect, reason = None, "outside_view"
        path, path_reason = self._closed_path(seed, region)
        if rect:
            score, bounds, ends = rect
            if path and _box_iou(path[1].bounds, bounds) >= .9:
                return (max(0.0, min(1.0, score)), path[1], "closed_path", list(ends)), None
            return (max(0.0, min(1.0, score)), box(*bounds), "bracket", list(ends)), None
        if path:
            return (path[0], path[1], "closed_path", None), None
        return None, path_reason or reason

    def _closed_path(self, seed, region):
        x0, y0, x1, y1 = seed.bounds
        w, h = x1-x0, y1-y0
        roi = box(x0-max(8, 1.6*w), y0-max(8, 1.6*h), x1+max(8, 1.6*w), y1+max(8, 1.6*h))
        if region:
            roi = roi.intersection(box(*region))
        ranked = []
        for p in (self.paths[i] for i in self.path_tree.query(roi)):
            if not roi.covers(p) or not p.is_valid or p.area < 4 or p.interiors:
                continue
            bx0, by0, bx1, by1 = p.bounds
            if not (.3 <= (bx1-bx0)/w <= 2.6 and .3 <= (by1-by0)/h <= 2.6
                    and .25 <= p.area/seed.area <= 3):
                continue
            intersection = p.intersection(seed).area
            coverage, precision = intersection/seed.area, intersection/p.area
            if coverage < .55 and not (precision >= .9 and coverage >= .3):
                continue
            # Require a shared extent on at least one axis. An arbitrary room
            # surrounding a small prediction is not evidence of its outline.
            aligned = sum(abs(a-b) <= max(2, size*.12) for a, b, size in
                          ((x0,bx0,w), (x1,bx1,w), (y0,by0,h), (y1,by1,h)))
            if aligned < 2:
                continue
            iou = intersection / (p.area + seed.area - intersection)
            score = .45*max(coverage, precision) + .4*iou + .15*aligned/4
            if any(p.equals(other[1]) for other in ranked):
                continue
            ranked.append((score, p))
        ranked.sort(key=lambda row: row[0], reverse=True)
        if not ranked:
            return None, None
        if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < .06:
            a, b = ranked[0][1], ranked[1][1]
            if a.intersection(b).area / a.union(b).area < .9:
                return None, "ambiguous_boundaries"
        return ranked[0], None


def refine_vector_candidates(candidates: list[dict], bundle: dict) -> list[dict]:
    """Replace highlight and measurement geometry, preserving detector evidence."""
    if not candidates or not (bundle.get("closed_paths") or bundle.get("lines") or bundle.get("shape_lines")
                              or bundle.get("fill_edges")):
        return candidates
    boundaries = VectorBoundaries(bundle)
    regions = {r["id"]: r["bbox_pdf"] for r in bundle.get("view_regions", [])}
    results = []
    for original in candidates:
        previous = original.get("vector_refinement", {})
        # SAM can run after assembly. Reapply the native boundary if it changed
        # the polygon; otherwise retain the first pass and its original evidence.
        if previous.get("version") == VERSION and (
            previous.get("status") == "matched" and original.get("polygon_pdf") == previous.get("polygon_pdf")
            or previous.get("status") == "unchanged" and original.get("polygon_pdf") == previous.get("original_polygon_pdf")
        ):
            results.append(original)
            continue
        parts = [p["bbox_pdf"] for p in (original.get("assembly_diagnostics") or {}).get("assembly_parts", [])
                 if p.get("role") in MEASURED_ROLES and p.get("bbox_pdf")]
        seed = unary_union([box(*p) for p in parts]).envelope if parts else _polygon(original.get("polygon_pdf"))
        if seed is None or seed.area <= 0:
            results.append(original)
            continue
        match, reason = boundaries.match(seed, regions.get(original.get("view_region_id")) or bundle.get("region_bbox_pdf"),
                                         original.get("view_family") or bundle.get("view_family"))
        candidate = {**original}
        evidence = {"version": VERSION, "status": "matched" if match else "unchanged",
                    "original_bbox_pdf": list(original["bbox_pdf"]),
                    "original_polygon_pdf": original.get("polygon_pdf"), "seed_bbox_pdf": list(seed.bounds)}
        if match:
            score, polygon, method, ends = match
            bounds = list(polygon.bounds)
            points = rect_polygon(bounds) if method == "bracket" else [list(p) for p in polygon.exterior.coords]
            candidate.update(polygon_pdf=points, bbox_pdf=bounds,
                             bbox_px=pdf_to_px_bbox(bounds, int(bundle.get("dpi") or 72)),
                             vector_geometry_score=round(score, 3), mask=None)
            evidence.update(method=method, score=round(score, 3), measurement_bbox_pdf=bounds, polygon_pdf=points)
            if ends:
                evidence["end_evidence"] = ends  # per long-axis end: corner | cap | far_corner | detector
        else:
            evidence["reason"] = reason
        candidate["vector_refinement"] = evidence
        results.append(candidate)
    return results
