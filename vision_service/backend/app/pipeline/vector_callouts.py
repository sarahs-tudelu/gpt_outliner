"""Read callout codes and connected leader routes before cross-view linking."""
from __future__ import annotations

from math import hypot

from shapely.geometry import Point, Polygon, box
from shapely.strtree import STRtree

from .canopy_identifiers import IDENTIFIER
from .drawing_marks import find_bubbles
from .system_context import TAG_ONLY

VERSION = "native-vector-callouts-v1"


def extract_vector_callouts(page, bundle):
    # Imports here avoid the document-context -> system-context import cycle.
    from .document_context import REFERENCE

    entries = []
    for bubble in find_bubbles(page):
        if bubble.get("kind") != "callout":
            continue
        (x, y), radius = bubble["center"], bubble["radius"]
        entries.append({"text": "/".join(filter(None, [bubble.get("detail"), bubble["sheet_code"]])),
                        "bbox_pdf": [x-radius, y-radius, x+radius, y+radius],
                        "sheet_code": bubble["sheet_code"], "detail_number": bubble.get("detail"),
                        "source": "pdf_vector_callout"})
    for text in bundle.get("texts", []):
        value = text.get("text", "")
        if not (IDENTIFIER.search(value) or REFERENCE.search(value) or TAG_ONLY.fullmatch(value)):
            continue
        if any(box(*entry["bbox_pdf"]).covers(box(*text["bbox"])) for entry in entries):
            continue
        entries.append({"text": value, "bbox_pdf": text["bbox"], "source": text.get("source", "pdf_text")})
    segments = [((l["x1"], l["y1"]), (l["x2"], l["y2"]))
                for l in bundle.get("shape_lines", bundle.get("lines", [])) if float(l.get("width") or 0) <= 1.5]
    # Duplicated PDF strokes do not create a branching leader.
    segments = list(dict.fromkeys(tuple(sorted(pair)) for pair in segments))
    points = [Point(p) for pair in segments for p in pair]
    tree = STRtree(points)
    records = []
    for entry in entries[:800]:
        frame = box(*entry["bbox_pdf"])
        height = entry["bbox_pdf"][3] - entry["bbox_pdf"][1]
        tolerance = min(8, max(4, height*.5))
        starts = tree.query(frame.buffer(tolerance))
        routes = []
        for endpoint_index in starts:
            index, side = divmod(int(endpoint_index), 2)
            a, b = segments[index][side], segments[index][1-side]
            if frame.buffer(tolerance).covers(Point(b)) or frame.distance(Point(a)) > tolerance:
                continue
            route, used = [a, b], {index}
            while len(route) <= 8:
                tip = route[-1]
                neighbors = []
                for end in tree.query(Point(tip).buffer(.8)):
                    other, end_side = divmod(int(end), 2)
                    if other not in used and hypot(points[end].x-tip[0], points[end].y-tip[1]) <= .8:
                        neighbors.append((other, segments[other][1-end_side]))
                if len(neighbors) != 1:
                    break
                other, next_tip = neighbors[0]
                used.add(other)
                route.append(next_tip)
            if len(route) > 8 or frame.buffer(tolerance).covers(Point(route[-1])):
                continue
            length = sum(hypot(b[0]-a[0], b[1]-a[1]) for a, b in zip(route, route[1:]))
            if length < 6 or length > 600:
                continue
            routes.append({"points": [list(p) for p in route], "tip": list(route[-1])})
        if routes:
            records.append({**entry, "version": VERSION, "leaders": routes})
    return records


def callout_targets(callout, polygons, region_boxes=None):
    """A leader must terminate at one unambiguous graphic, not just pass it."""
    targets = set()
    for route in callout.get("leaders", []):
        tip = Point(route["tip"])
        hits = []
        for index, polygon in enumerate(polygons):
            if polygon is None or polygon.distance(tip) > 3:
                continue
            region = (region_boxes or {}).get(index)
            if region and not box(*region).covers(box(*callout["bbox_pdf"]).centroid):
                continue
            hits.append(index)
        if len(hits) > 1:
            return None
        targets.update(hits)
    return next(iter(targets)) if len(targets) == 1 else None


def bind_vector_callouts(features, bundle):
    from .document_context import REFERENCE
    from .plan_projections import normalize_sheet_code

    polygons, region_boxes = [], {}
    regions = {r["id"]: r["bbox_pdf"] for r in bundle.get("view_regions", [])}
    for index, feature in enumerate(features):
        props = feature.get("properties") or {}
        coordinates = (feature.get("geometry") or {}).get("coordinates") or []
        polygon = Polygon(coordinates[0]) if coordinates else box(*props["bbox_pdf"])
        polygons.append(polygon if polygon.is_valid else None)
        region = regions.get((props.get("diagnostics") or {}).get("view_region_id"))
        if region:
            region_boxes[index] = region
    for callout in bundle.get("vector_callouts", []):
        target = callout_targets(callout, polygons, region_boxes)
        if target is None:
            continue
        diagnostics = features[target]["properties"].setdefault("diagnostics", {})
        label = {**callout, "bbox": callout["bbox_pdf"], "binding_method": "vector_leader"}
        labels = diagnostics.setdefault("vector_callout_labels", [])
        if label not in labels:
            labels.append(label)
        references = []
        if callout.get("sheet_code"):
            references.append((callout.get("detail_number"), callout["sheet_code"]))
        references.extend((m[1], m[2]) for m in REFERENCE.finditer(callout["text"]))
        saved = diagnostics.setdefault("callout_references", [])
        for detail, sheet in references:
            reference = {"detail_number": detail, "sheet_code": normalize_sheet_code(sheet),
                         "method": "vector_leader", "source": callout["source"],
                         "bbox_pdf": callout["bbox_pdf"], "leaders": callout["leaders"]}
            if reference not in saved:
                saved.append(reference)
