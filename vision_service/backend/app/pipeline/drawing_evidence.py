"""Deterministic cross-sheet evidence for the document composer.

Reads only the source PDF's native vectors and text: reference marks (grid
bubbles, section/detail callouts, view titles), written dimensions and grid-bay
registrations. The composer uses them to join views of one physical canopy and
to report its written dimensions without a vision or language model. Evidence
never creates a canopy; it only annotates features the detectors produced, and a
page whose evidence cannot be read keeps its features unchanged.
"""
from __future__ import annotations

import math
import re
from typing import Any

import fitz

from .dimensions import bind_dimensions, extract_dimensions, measured_extent, view_scales
from .drawing_marks import assign_view, extract_drawing_marks, page_lines, page_primitives, page_words
from .grid_registration import _side, interval_iou, map_plan_registration, plan_frame, register_elevation, register_plan
from .pattern_registration import fit_pattern
from .levels import ROOF, canopy_level_from_datums, canopy_notes, canopy_relation, level_datums, plan_level, floor_conflict
from .building_directions import caption_face, view_north, wall_face, pattern_direction, north_from_grid_faces
from .view_identity import feature_view_family

EVIDENCE_VERSION = "drawing-evidence-v4"
STACK_MIN_IOU = 0.6
NOTE_REACH = 90.0
ELIGIBLE_CLASSES = frozenset({"canopy", "projection_candidate"})
MEASURED_ROLES = frozenset({"deck", "outline", "slat"})
SECTION_TITLE = re.compile(r"\b(?:SECTIONS?|DETAILS?)\b", re.I)
PLAN_TITLE = re.compile(r"\bPLANS?\b", re.I)
DETAIL_TOKEN = re.compile(r"^(?:\d{1,3}[A-Z]?|[A-Z]\d{0,2})$")
MAX_CUT_REACH = 600.0


def extract_page_evidence(page: fitz.Page) -> dict[str, Any]:
    primitives = page_primitives(page)
    words, lines = page_words(page), page_lines(page)
    marks = extract_drawing_marks(page, primitives=primitives, words=words, lines=lines)
    dimensions = extract_dimensions(page, marks=marks, primitives=primitives, lines=lines)
    datums = level_datums(lines)
    for datum in datums:
        datum["view"] = (assign_view([datum["x"][0], datum["y"] - 4, datum["x"][1], datum["y"]], marks) or {}).get("title")
    return {"version": EVIDENCE_VERSION, "marks": marks, "dimensions": dimensions,
            "view_scales": view_scales(dimensions, marks), "canopy_notes": canopy_notes(lines),
            "level_datums": datums}


def extract_document_evidence(source: Any, page_numbers: list[int]) -> dict[str, Any]:
    """Evidence for each source page; a failing page records its error and is skipped."""
    from .document_context import NATIVE_PDF_LOCK, open_source_pdf

    pages: dict[str, Any] = {}
    with NATIVE_PDF_LOCK, open_source_pdf(source) as document:
        for number in page_numbers:
            try:
                pages[str(number)] = extract_page_evidence(document[number - 1])
            except Exception as exc:
                pages[str(number)] = {"version": EVIDENCE_VERSION, "error": f"{type(exc).__name__}: {exc}"}
            fitz.TOOLS.store_shrink(100)
    return {"version": EVIDENCE_VERSION, "pages": pages}


def measurement_box(feature: dict[str, Any]) -> list[float] | None:
    """The drawn canopy extent: deck/outline parts when known, else the feature box."""
    props = feature.get("properties") or {}
    refined = (props.get("diagnostics") or {}).get("vector_refinement") or {}
    if (refined.get("status") == "matched" and refined.get("measurement_bbox_pdf")
            and refined["measurement_bbox_pdf"] == props.get("bbox_pdf")):
        return refined["measurement_bbox_pdf"]
    parts = [part["bbox_pdf"] for part in (props.get("diagnostics") or {}).get("assembly_parts") or []
             if part.get("role") in MEASURED_ROLES and part.get("bbox_pdf")]
    if parts:
        return [min(p[0] for p in parts), min(p[1] for p in parts), max(p[2] for p in parts), max(p[3] for p in parts)]
    return props.get("bbox_pdf")


def _ray_interval(ray: dict[str, Any], box: list[float]) -> tuple[float, float] | None:
    (sx, sy), (dx, dy) = ray["start"], ray["direction"]
    t0, t1 = 0.0, math.inf
    for start, step, lo, hi in ((sx, dx, box[0], box[2]), (sy, dy, box[1], box[3])):
        if abs(step) < 1e-9:
            if not lo <= start <= hi:
                return None
            continue
        a, b = (lo - start) / step, (hi - start) / step
        t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
    return (t0, t1) if t0 <= t1 else None


def _covered(coverage: list[list[float]], lo: float, hi: float) -> float:
    if hi <= lo:
        return 1.0
    total = sum(max(0.0, min(b, hi) - max(a, lo)) for a, b in coverage)
    return total / (hi - lo)


def section_cut_targets(marks: dict[str, Any], boxes: dict[Any, list[float]],
                        views: dict[Any, str | None]) -> dict[Any, list[dict[str, Any]]]:
    """Callouts whose cut or leader line runs into a canopy on the same sheet.

    A drawn line that reaches the canopy is a ``section_cut``. A marker in the
    same view whose short cut stub points straight at the canopy, with no other
    canopy in between, is a weaker ``section_marker`` reference.
    """
    found: dict[Any, list[dict[str, Any]]] = {}
    for callout in marks.get("callouts") or []:
        ray = callout.get("cut_ray")
        if not ray or not callout.get("sheet_code"):
            continue
        hits = []
        for key, box in boxes.items():
            interval = _ray_interval(ray, [box[0] - 2, box[1] - 2, box[2] + 2, box[3] + 2])
            if interval and interval[0] <= MAX_CUT_REACH:
                hits.append((interval[0], key))
        if not hits:
            continue
        distance, key = min(hits)
        drawn = _covered(ray.get("coverage") or [], 0.0, distance) >= 0.6
        same_view = callout.get("view") is not None and callout.get("view") == views.get(key)
        if not drawn and not same_view:
            continue
        found.setdefault(key, []).append({
            "detail_number": callout.get("detail"), "sheet_code": callout["sheet_code"],
            "method": "section_cut" if drawn else "section_marker", "source": "drawing_marks",
            "marker_center": callout["center"], "distance_pt": round(distance, 1)})
    return found


def _family(feature: dict[str, Any], page: dict[str, Any], title: str | None) -> str:
    family = feature_view_family(feature, page.get("view_family") or "elevation")
    if family != "elevation":
        return family
    if title:
        return "section" if SECTION_TITLE.search(title) and "ELEVATION" not in title.upper() else family
    # No titled view: fall back to the sheet's own routed type (a wall-section sheet).
    sheet_type = (page.get("view_routing") or {}).get("sheet_type")
    return "section" if sheet_type in {"section", "detail"} else family


def _eligible(page: dict[str, Any]) -> list[dict[str, Any]]:
    return [feature for feature in page.get("features") or []
            if (feature.get("properties") or {}).get("class") in ELIGIBLE_CLASSES
            and measurement_box(feature)]


def apply_drawing_evidence(pages: list[dict[str, Any]], evidence: dict[str, Any] | None) -> dict[str, Any]:
    """Annotate eligible features with views, cut references, dimensions and grid registrations."""
    summary = {"version": EVIDENCE_VERSION, "pages_with_evidence": 0, "features": 0, "section_cuts": 0,
               "dimensioned_features": 0, "registered_features": 0, "plan_frames": 0}
    by_page = (evidence or {}).get("pages") or {}
    if not by_page:
        return summary
    frames: dict[int, dict[str, Any]] = {}
    annotated: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any] | None, str]] = []
    for page in pages:
        page_evidence = by_page.get(str(page.get("page_number")))
        if not page_evidence or "marks" not in page_evidence or page.get("duplicate_of_page"):
            continue
        summary["pages_with_evidence"] += 1
        marks = page_evidence["marks"]
        features = _eligible(page)
        boxes = {id(feature): measurement_box(feature) for feature in features}
        views = {id(feature): assign_view(boxes[id(feature)], marks, page.get("view_regions")) for feature in features}
        titles = {key: (view or {}).get("title") for key, view in views.items()}
        cuts = section_cut_targets(marks, boxes, titles)
        scales = page_evidence.get("view_scales") or {}
        dimensions = page_evidence.get("dimensions") or []
        for feature in features:
            key = id(feature)
            props = feature.setdefault("properties", {})
            diag = props.setdefault("diagnostics", {})
            if (diag.get("building_face") or {}).get("source") == "elevation_caption":
                diag.pop("face", None)
                diag.pop("building_face", None)
            view, title = views[key], titles[key]
            family = _family(feature, page, title)
            summary["features"] += 1
            if view:
                diag["drawing_view"] = {k: view.get(k) for k in ("source", "title", "number", "scale") if view.get(k) is not None}
                if view.get("number"):
                    existing = {token for token in diag.get("detail_numbers") or [] if DETAIL_TOKEN.match(str(token))}
                    diag["detail_numbers"] = sorted(existing | {str(view["number"]).upper()})
            face = caption_face(title) if family == "elevation" else None
            if face:
                diag["face"] = face
                diag["building_face"] = {"direction": face, "source": "elevation_caption", "title": title}
            if cuts.get(key):
                references = list(diag.get("callout_references") or [])
                known = {(str(r.get("detail_number") or "").upper(), str(r.get("sheet_code") or "").upper()) for r in references}
                for reference in cuts[key]:
                    if (str(reference["detail_number"] or ""), reference["sheet_code"]) not in known:
                        references.append(reference)
                        summary["section_cuts"] += 1
                diag["callout_references"] = references
            scale_info = scales.get(title) or {}
            scale = scale_info.get("paper_in_per_ft") or ((view or {}).get("scale") or {}).get("paper_in_per_ft")
            consistent = [record for record in dimensions
                          if not record.get("standard_scale") or not scale
                          or abs(record["standard_scale"] - scale) / scale <= 0.025]
            others = [boxes[id(other)] for other in features if other is not feature]
            bound = bind_dimensions(boxes[key], family, consistent, view=title, others=others)
            if bound["values"]:
                props["dimensions"] = bound["values"]
                summary["dimensioned_features"] += 1
            diag["dimension_evidence"] = bound["evidence"]
            diag["drawing_scale"] = {"paper_in_per_ft": scale, "measured": scale_info.get("measured"),
                                     "caption": scale_info.get("caption"), "votes": scale_info.get("votes", 0)}
            estimate = measured_extent(boxes[key], family, scale)
            if estimate:
                diag["box_edge_inches"] = estimate
            diag["drawing_family"] = family
            level = _feature_level(feature, family, view, page, page_evidence, boxes)
            diag.pop("drawing_level", None)
            if level:
                diag["drawing_level"] = level
            diag["drawing_evidence_version"] = EVIDENCE_VERSION
            annotated.append((page, feature, marks, view, family))
        if page_is_plan(page, marks):
            frame = plan_frame({"grid_lines": _plan_rows(marks)})
            if frame:
                frames[int(page["page_number"])] = frame
    summary["plan_frames"] = len(frames)
    for page, feature, marks, view, family in annotated:
        diag = feature["properties"]["diagnostics"]
        box = measurement_box(feature)
        registrations = []
        number = int(page["page_number"])
        if family == "plan" and number in frames:
            registrations += [{**reg, "plan_page": number} for reg in register_plan(box, frames[number])]
        elif family != "plan":
            title = (view or {}).get("title")
            rows = [row for row in marks.get("grid_lines") or [] if title is None or row.get("view") in (None, title)]
            for plan_page, frame in frames.items():
                # On a mixed sheet an elevation may register to the plan beside it,
                # but only from its own titled view.
                if plan_page == number and (not title or PLAN_TITLE.search(title)):
                    continue
                reg = register_elevation(box, rows, frame)
                if reg:
                    registrations.append({**reg, "plan_page": plan_page})
        if registrations:
            diag["grid_registration"] = registrations
            summary["registered_features"] += 1
    _infer_plan_directions(annotated, by_page)
    _mark_stacked_levels(annotated)
    summary["pattern_registered_features"] = _pattern_registrations(annotated, by_page)
    for page, feature, _marks, _view, family in annotated:
        if family != "plan":
            continue
        # An outline's depth, measured along the axis its wall is perpendicular to,
        # is what an elevation of the adjoining face shows end-on.
        diag = feature["properties"]["diagnostics"]
        x0, y0, x1, y1 = measurement_box(feature)
        own = [r for r in diag.get("grid_registration") or [] if r["plan_page"] == int(page["page_number"])]
        if own:
            along = own[0]["plan_axis"]
            diag["end_on_registration"] = [{"plan_page": own[0]["plan_page"], "plan_axis": "y" if along == "x" else "x",
                                            "interval": [y0, y1] if along == "x" else [x0, x1], "side": None, "method": "end_on"}]
    summary["plan_stacks"] = _stack_plan_outlines(annotated, frames)
    return summary


def _plan_rows(marks: dict[str, Any]) -> list[dict[str, Any]]:
    """Grid rows of the plan view; on a mixed sheet, elevation rows are excluded."""
    rows = marks.get("grid_lines") or []
    planned = [row for row in rows if row.get("view") and PLAN_TITLE.search(str(row["view"]))]
    return planned or [row for row in rows if not row.get("view") or not SECTION_TITLE.search(str(row["view"]))
                       and "ELEVATION" not in str(row["view"]).upper()]


def page_is_plan(page: dict[str, Any], marks: dict[str, Any]) -> bool:
    """A sheet whose plan view carries a grid; routing alone is not required."""
    rows = marks.get("grid_lines") or []
    if page.get("view_family") == "plan":
        return bool(rows)
    titled = [row for row in rows if row.get("view") and PLAN_TITLE.search(str(row["view"]))]
    return bool(titled) or ({"x", "y"} <= {row["axis"] for row in rows}
                            and any(PLAN_TITLE.search(str(t.get("title"))) for t in marks.get("view_titles") or []))


def _feature_level(feature: dict[str, Any], family: str, view: dict[str, Any] | None, page: dict[str, Any],
                   page_evidence: dict[str, Any], boxes: dict[int, list[float]]) -> dict[str, Any] | None:
    """Floor evidence for one canopy view; ``explicit`` marks what the drawing states.

    A plan outline sits at its plan's floor when a note says CANOPY ABOVE, below it
    when a note says CANOPY BELOW, and is only assumed to be at the plan's floor
    otherwise. Canopies on a roof plan are below the roof. Elevation and section
    canopies take the floor datum drawn under them in the same view.
    """
    box = boxes[id(feature)]
    title = (view or {}).get("title")
    if family == "plan":
        floor = plan_level([title] if title else []) or plan_level([str(page.get("sheet_title") or "")])
        relation, note = None, None
        texts = [str(a.get("text") or "") for a in (feature["properties"].get("diagnostics") or {}).get("text_anchors") or []]
        relation = next((r for r in map(canopy_relation, texts) if r), None)
        if relation is None:
            near = [(_distance(n["bbox"], box), n) for n in page_evidence.get("canopy_notes") or []]
            near = [(d, n) for d, n in near if d <= NOTE_REACH
                    and all(_distance(n["bbox"], other) > d for key, other in boxes.items() if key != id(feature))]
            if near:
                note = min(near, key=lambda item: item[0])[1]
                relation = note["relation"]
        if floor is None:
            return {"relation": relation, "note": (note or {}).get("text")} if relation else None
        if relation == "above":
            return {"plan_level": floor, "level": floor, "relation": "above", "explicit": True, "note": (note or {}).get("text")}
        if relation == "below" or floor == ROOF:
            return {"plan_level": floor, "level": None, "relation": "below", "explicit": True, "note": (note or {}).get("text")}
        return {"plan_level": floor, "level": floor, "relation": "at", "explicit": False}
    datums = [d for d in page_evidence.get("level_datums") or [] if title is None or d.get("view") in (None, title)]
    level = canopy_level_from_datums(box, datums)
    return {"level": level, "relation": "at", "explicit": True, "source": "floor_datum"} if level is not None else None


def _distance(a: list[float], b: list[float]) -> float:
    dx = max(0.0, a[0] - b[2], b[0] - a[2])
    dy = max(0.0, a[1] - b[3], b[1] - a[3])
    return math.hypot(dx, dy)


def _stack_plan_outlines(annotated: list, frames: dict[int, dict[str, Any]]) -> int:
    """Group outlines drawn in the same grid bay on different plan sheets.

    The group only records that the plans repeat a location; whether that is one
    canopy or several stacked ones is decided by the composer from levels and
    elevations. Each sheet contributes at most one outline per stack.
    """
    if len(frames) < 2:
        return 0
    reference = max(frames, key=lambda number: len(frames[number]["x"]) + len(frames[number]["y"]))
    outlines = []
    for page, feature, _marks, _view, family in annotated:
        number = int(page["page_number"])
        if family != "plan" or number not in frames:
            continue
        diag = feature["properties"]["diagnostics"]
        own = [r for r in diag.get("grid_registration") or [] if r["plan_page"] == number]
        mapped = [r if number == reference else map_plan_registration(r, frames[number], frames[reference]) for r in own]
        mapped = [r for r in mapped if r]
        if mapped:
            outlines.append({"page": number, "diag": diag, "regs": mapped})
    parent = list(range(len(outlines)))

    def root(i: int) -> int:
        while parent[i] != i:
            i = parent[i]
        return i

    pairs = []
    for i, a in enumerate(outlines):
        for j in range(i + 1, len(outlines)):
            b = outlines[j]
            if a["page"] == b["page"]:
                continue
            score = max((interval_iou(x["interval"], y["interval"]) for x in a["regs"] for y in b["regs"]
                         if x["plan_axis"] == y["plan_axis"] and not (x.get("side") and y.get("side") and x["side"] != y["side"])),
                        default=0.0)
            if score >= STACK_MIN_IOU:
                pairs.append((score, i, j))
    for _, i, j in sorted(pairs, reverse=True):
        ri, rj = root(i), root(j)
        pages_i = {outlines[k]["page"] for k in range(len(outlines)) if root(k) == ri}
        pages_j = {outlines[k]["page"] for k in range(len(outlines)) if root(k) == rj}
        if ri != rj and not pages_i & pages_j:
            parent[rj] = ri
    groups: dict[int, list[int]] = {}
    for i in range(len(outlines)):
        groups.setdefault(root(i), []).append(i)
    stacks = 0
    for members in groups.values():
        if len(members) < 2:
            continue
        stacks += 1
        for i in members:
            outlines[i]["diag"]["plan_stack"] = {"id": f"plan-stack-{stacks:03d}", "pages": sorted(outlines[k]["page"] for k in members),
                                                 "reference_page": reference}
    return stacks


def _raw_plan_registrations(box: list[float], page_number: int) -> list[dict[str, Any]]:
    """An outline's run along its wall in its own sheet's coordinates (no grid needed)."""
    x0, y0, x1, y1 = box
    horizontal = (x1 - x0) >= (y1 - y0)
    interval = [x0, x1] if horizontal else [y0, y1]
    return [{"method": "plan_raw", "plan_axis": "x" if horizontal else "y", "side": None, "bay": ["", ""],
             "interval": [round(v, 2) for v in interval], "plan_page": page_number}]


def _scale(by_page: dict[str, Any], page_number: int, title: str | None) -> float | None:
    info = ((by_page.get(str(page_number)) or {}).get("view_scales") or {}).get(title) or {}
    return info.get("paper_in_per_ft")


def _wall_runs(outlines: list, axis: str) -> list[list]:
    """Keep parallel but spatially separate plan walls out of the same pattern."""
    along, across = (0, 1) if axis == "x" else (1, 0)
    members = [(feature, diag, box) for feature, diag, box in outlines
               if box[along + 2] - box[along] >= 1.5 * (box[across + 2] - box[across])]
    groups = []
    for item in sorted(members, key=lambda item: (item[2][across] + item[2][across + 2], str(item[0].get("id")))):
        box = item[2]
        center = (box[across] + box[across + 2]) / 2
        # Complete-link grouping prevents a chain of stepped walls bridging facades.
        group = next((g for g in groups if all(
            abs(center - (other[2][across] + other[2][across + 2]) / 2)
            <= 2 * max(box[across + 2] - box[across], other[2][across + 2] - other[2][across])
            for other in g)), None)
        if group is None:
            groups.append([item])
        else:
            group.append(item)
    return groups


def _wall_side(wall: list, outlines: list, axis: str) -> str | None:
    """Infer an outer side only with perpendicular runs giving plan context.

    This is a layout hypothesis, not a north-arrow reading. Pattern links stay
    in the identity audit even with this independent geometric direction cue.
    """
    across = 1 if axis == "x" else 0
    if not _wall_runs(outlines, "y" if axis == "x" else "x"):
        return None
    low = min(box[across] for _, _, box in outlines)
    high = max(box[across + 2] for _, _, box in outlines)
    centers = [(box[across] + box[across + 2]) / 2 for _, _, box in wall]
    if high <= low:
        return None
    sides = ("top", "bottom") if axis == "x" else ("left", "right")
    if max(centers) < low + 0.35 * (high - low):
        return sides[0]
    if min(centers) > low + 0.65 * (high - low):
        return sides[1]
    return None


def _elevation_bands(members: list) -> list[list]:
    """Separate vertically disjoint untitled canopy rows without inventing captions."""
    bands = []
    for item in sorted(members, key=lambda item: (item[1][1], item[1][0])):
        box = item[1]
        band = next((g for g in bands if all(min(box[3], b[3]) > max(box[1], b[1]) for _, b in g)), None)
        if band is None:
            bands.append([item])
        else:
            band.append(item)
    return bands


def _mark_stacked_levels(annotated: list) -> None:
    views = {}
    for page, feature, _marks, view, family in annotated:
        if family == "elevation":
            diag = feature["properties"]["diagnostics"]
            floor = diag.get("drawing_level") or {}
            if floor.get("level") is not None:
                views.setdefault((page["page_number"], (view or {}).get("title")), []).append((floor, measurement_box(feature)))
    for members in views.values():
        for floor, box in members:
            levels = {floor["level"]} | {other["level"] for other, b in members
                       if interval_iou([box[0], box[2]], [b[0], b[2]]) >= .5}
            if len(levels) > 1:
                floor["stacked_levels"] = sorted(levels)


def _infer_plan_directions(annotated: list, by_page: dict) -> None:
    plans, votes = {}, {}
    for page, feature, marks, view, family in annotated:
        number, title = int(page["page_number"]), (view or {}).get("title")
        if family == "plan":
            plans.setdefault(number, {}).setdefault(title, []).append((page, feature, marks))
        face = caption_face(title) if family == "elevation" else None
        if face:
            for reg in feature["properties"]["diagnostics"].get("grid_registration") or []:
                votes.setdefault(reg["plan_page"], []).append({**reg, "face": face, "title": title, "source_page": number})
    for number, views in plans.items():
        marks = (by_page.get(str(number)) or {}).get("marks") or {}
        marks["inferred_north"] = []  # recompute after edits
        # Grid frames are page scoped; never transplant orientation between two
        # separately rotated plans sharing a sheet.
        if len(views) == 1:
            title = next(iter(views))
            north = north_from_grid_faces(votes.get(number) or [])
            if north:
                marks["inferred_north"] = [{**north, "view": title}]
        for title, members in views.items():
            north = view_north(marks, title)
            for page, feature, _marks in members:
                diag = feature["properties"]["diagnostics"]
                diag.pop("building_face", None)
                if north:
                    diag["building_orientation"] = north
                else:
                    diag.pop("building_orientation", None)
            if not north:
                continue
            outlines = [(feature, feature["properties"]["diagnostics"], measurement_box(feature)) for _, feature, _ in members]
            for axis in ("x", "y"):
                for wall in _wall_runs(outlines, axis):
                    side = _wall_side(wall, outlines, axis)
                    face = wall_face(side, north["north"])
                    if face:
                        for _, diag, _ in wall:
                            diag["building_face"] = {"direction": face, "source": "orientation_and_plan_wall",
                                                     "side": side, "orientation": north}


def _pattern_registrations(annotated: list, by_page: dict[str, Any]) -> int:
    """Place elevation views that no grid could place by matching their canopy pattern
    to each plan sheet's outlines. Only matched canopies are registered."""
    plans: dict[tuple[int, str], list] = {}
    views: dict[tuple[int, str], list[tuple[dict[str, Any], list[float]]]] = {}
    for _page, feature, _marks, _view, _family_name in annotated:
        diag = feature["properties"]["diagnostics"]
        # Saved features may contain a prior composition. Rebuild owned evidence
        # so moved/deleted outlines cannot leave obsolete correspondences behind.
        diag["grid_registration"] = [r for r in diag.get("grid_registration") or []
                                     if r.get("method") not in {"canopy_pattern", "plan_raw"}]
    for page, feature, _marks, view, family in annotated:
        number = int(page["page_number"])
        diag = feature["properties"]["diagnostics"]
        box = measurement_box(feature)
        if family == "plan":
            if not any(r["plan_page"] == number for r in diag.get("grid_registration") or []):
                diag["grid_registration"] = list(diag.get("grid_registration") or []) + _raw_plan_registrations(box, number)
            plans.setdefault((number, str((view or {}).get("title") or "")), []).append((feature, diag, box))
        elif family == "elevation":
            views.setdefault((number, str((view or {}).get("title") or "")), []).append((diag, box))
    registered = 0
    localized = []
    for (number, title), members in views.items():
        floors = {diag.get("drawing_level", {}).get("level") for diag, _ in members}
        stacked = any(len(diag.get("drawing_level", {}).get("stacked_levels") or []) > 1 for diag, _ in members)
        groups = ([members] if title else _elevation_bands(members)) if not stacked else [
            [(diag, box) for diag, box in members if diag.get("drawing_level", {}).get("level") == level]
            for level in sorted(floors, key=lambda value: -1 if value is None else value)]
        localized.extend((number, title, group) for group in groups)
    for number, title, members in localized:
        for (plan_page, plan_title), outlines in plans.items():
            if plan_page == number and (not title or PLAN_TITLE.search(title)):
                continue
            if any(r["plan_page"] == plan_page and r.get("method") == "grid_row_fit"
                   for diag, _ in members for r in diag.get("grid_registration") or []):
                continue
            elevation_scale, plan_scale = _scale(by_page, number, title or None), _scale(by_page, plan_page, plan_title)
            hint = plan_scale / elevation_scale if elevation_scale and plan_scale else None
            source = [(box[0], box[2]) for _, box in members]
            candidates = []
            marks = (by_page.get(str(plan_page)) or {}).get("marks") or {}
            north = view_north(marks, plan_title or None)
            face = caption_face(title)
            for axis in ("x", "y"):
                along = 0 if axis == "x" else 1
                for wall in _wall_runs(outlines, axis):
                    side = _wall_side(wall, outlines, axis)
                    direction = (1 if side in {"bottom", "left"} else -1) if side else None
                    if north:
                        direction_face = wall_face(side, north["north"])
                        if face and direction_face and face != direction_face:
                            continue
                        facing_direction = pattern_direction(axis, face, north["north"]) if face else None
                        if facing_direction is not None:
                            if direction is not None and facing_direction != direction:
                                continue
                            direction = facing_direction
                    fit = fit_pattern(source, [(box[along], box[along + 2]) for _, _, box in wall],
                                      slope_hint=hint, direction=direction)
                    if fit:
                        # Two width/spacing anchors determine their own fit;
                        # scale agreement cannot independently locate a facade.
                        if fit["support"] < 3:
                            continue
                        if any(floor_conflict(members[i][0].get("drawing_level") or {}, wall[j][1].get("drawing_level") or {})
                               for i, j, _score in fit["matches"]):
                            continue
                        candidates.append((fit, axis, wall))
            if not candidates:
                continue
            candidates.sort(key=lambda c: (c[0]["support"], sum(m[2] for m in c[0]["matches"])), reverse=True)
            fit, axis, wall = candidates[0]
            if len(candidates) > 1:
                runner = candidates[1][0]
                best_mean = sum(m[2] for m in fit["matches"]) / fit["support"]
                runner_mean = sum(m[2] for m in runner["matches"]) / runner["support"]
                if runner["support"] >= 0.8 * fit["support"] and runner_mean >= best_mean - 0.05:
                    continue  # another wall/axis explains essentially the same pattern
            # Preserve actual correspondences; never register extrapolated boxes.
            for i, j, _score in fit["matches"]:
                diag, box = members[i]
                target = wall[j][0].get("id")
                if target is None:
                    continue
                a, b = sorted((fit["slope"] * box[0] + fit["offset"], fit["slope"] * box[2] + fit["offset"]))
                diag.setdefault("grid_registration", []).append({
                    "method": "canopy_pattern", "plan_page": plan_page, "plan_axis": axis,
                    "side": _side(axis, fit["slope"]), "interval": [round(a, 2), round(b, 2)], "bay": ["", ""],
                    "shared_labels": fit["support"], "scale_checked": fit["scale_checked"], "matched": True,
                    "target_feature_id": target})
                registered += 1
    return registered
