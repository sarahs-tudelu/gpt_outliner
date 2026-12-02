"""Spatial text evidence shared by proposal generation and system classification.

Text and confirmation symbols cannot create a system without a graphic anchor.
Every text binding retains its source and method for review.
"""
from __future__ import annotations

import re
from math import hypot
from typing import Any

from .coordinates import bbox_iou

CLASSIFICATION_VERSION = "pdf-text-luna-v4"
CANOPY_TEXT = re.compile(r"\b(?:canop(?:y|ies)|awning|sun\s*shade|pergola|trellis|shade\s+structure)\b", re.I)
VETO_TEXT = re.compile(r"\b(?:tree|vegetation|forest|bed)\s+canopy\b|\b(?:exhaust|range|canopy)\s+hood\b|\bcanopy\s+exhaust\b", re.I)
MECHANICAL_TEXT = re.compile(r"\b(?:duct|pipe|piping|plumbing|mechanical|trapeze|unistrut|equipment\s+support)\b", re.I)
ROD_TEXT = re.compile(r"\b(?:hang[ae]r|threaded)\s+rod\b", re.I)
TAG = r"(?:CAN\s*[-.]\s*\d+[A-Z]?|AW\s*[-.]\s*\d+[A-Z]?|10\s*73\s*\d{2}|\d{1,3}(?:\.\d{1,3})?)"
TAG_ONLY = re.compile(rf"^\s*({TAG})\s*$", re.I)
TAG_ROW = re.compile(rf"^\s*({TAG})\s*(?:[-:.)]\s*|\s+)(.+)$", re.I)
VIEW_TEXT = re.compile(r"\b(section|detail|elevation|plan)\b", re.I)
# Overhead-projection confusers that share the dashed plan outline with canopies.
# They veto a bound plan projection only when the same label carries no canopy word,
# so "LINE OF CANOPY DECK ABOVE" stays an anchor while "ROOF OVERHANG ABOVE" vetoes.
PLAN_VETO_TEXT = re.compile(
    r"\b(?:balcon(?:y|ies)|overhangs?|soffits?|eaves?|parapets?|planters?"
    r"|roof\s+(?:above|line|edge|outline|overhang)|line\s+of\s+roof"
    r"|(?:floor|slab|mezzanine|stair|ramp|deck)\s+above)\b",
    re.I,
)


def bbox_distance(a: list[float], b: list[float]) -> float:
    return hypot(max(a[0] - b[2], b[0] - a[2], 0.0), max(a[1] - b[3], b[1] - a[3], 0.0))


def _tag_key(text: str) -> str:
    return re.sub(r"[\s.-]", "", text.upper())


def split_keynote_rows(entries: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], set[str]]:
    """Join separate number/description PDF lines only inside a structured table.

    Require aligned KEY NOTE and DESCRIPTION headers and at least two contiguous,
    aligned rows. Nearby numbers alone cannot turn drawing notes into definitions.
    Coordinates must already be in the displayed page frame (including rotation).
    """
    headers = [entry for entry in entries if re.fullmatch(r"KEY\s*NOTES?|KEY\s*NOTE\s*(?:NO\.?|NUMBER)", entry["text"], re.I)]
    descriptions = [entry for entry in entries if re.fullmatch(r"DESCRIPTION", entry["text"], re.I)]
    rows, members = [], set()
    for header in headers:
        hb = header["bbox_pdf"]
        height = max(1.0, hb[3] - hb[1])
        peers = [entry for entry in descriptions if entry["bbox_pdf"][0] > hb[2]
                 and abs(entry["bbox_pdf"][1] - hb[1]) <= height * .5]
        if len(peers) != 1:
            continue
        db = peers[0]["bbox_pdf"]
        tags = sorted([entry for entry in entries if TAG_ONLY.fullmatch(entry["text"])
                       and hb[0] - height * 2 <= entry["bbox_pdf"][0] <= hb[2]
                       and entry["bbox_pdf"][2] < db[0] and entry["bbox_pdf"][1] >= hb[3]],
                      key=lambda entry: entry["bbox_pdf"][1])
        table, previous_bottom = [], hb[3]
        for tag in tags:
            tb = tag["bbox_pdf"]
            if tb[1] - previous_bottom > height * 4:
                break
            matches = []
            for entry in entries:
                box = entry["bbox_pdf"]
                overlap = min(tb[3], box[3]) - max(tb[1], box[1])
                if (hb[2] < box[0] <= db[2] and not TAG_ONLY.fullmatch(entry["text"])
                        and overlap >= .65 * max(1.0, min(tb[3] - tb[1], box[3] - box[1]))):
                    matches.append(entry)
            if len(matches) != 1:
                break
            description = matches[0]
            if table and (abs(tb[0] - table[0][0]["bbox_pdf"][0]) > height
                          or abs(description["bbox_pdf"][0] - table[0][1]["bbox_pdf"][0]) > height):
                break
            table.append((tag, description))
            previous_bottom = max(tb[3], description["bbox_pdf"][3])
        if len(table) < 2:
            continue
        for tag, description in table:
            if tag["id"] in members or description["id"] in members:
                continue
            tb, box = tag["bbox_pdf"], description["bbox_pdf"]
            weak = tag.get("weak_anchor") or description.get("weak_anchor")
            rows.append({**description, "id": f"{tag['id']}+{description['id']}",
                         "text": f"{tag['text']} {description['text']}",
                         "bbox_pdf": [min(tb[0], box[0]), min(tb[1], box[1]), max(tb[2], box[2]), max(tb[3], box[3])],
                         "definition_method": "aligned_keynote_table",
                         "definition_tag_bbox_pdf": tb, "definition_text_bbox_pdf": box,
                         **({"weak_anchor": True, "source": "luna_vision"} if weak else {})})
            members.update((tag["id"], description["id"]))
    return rows, members


def prepare_classification_context(bundle: dict[str, Any]) -> dict[str, Any]:
    """Parse native text (or spatial OCR entries supplied in the bundle)."""
    entries = []
    for index, block in enumerate(bundle.get("texts", [])):
        if not block.get("bbox") or not block.get("text"):
            continue
        entries.append({"id": f"text-{index + 1:04d}", "text": " ".join(block["text"].split()),
                        "bbox_pdf": [float(v) for v in block["bbox"]], "source": block.get("source", "pdf_text"),
                        **({"weak_anchor": True, "approximate_bbox": True} if block.get("source") == "luna_vision" else {})})
    split_rows, table_members = split_keynote_rows(entries)
    definitions: dict[str, list[dict[str, Any]]] = {}
    for entry in [*entries, *split_rows]:
        row = TAG_ROW.match(entry["text"])
        if row:
            definitions.setdefault(_tag_key(row[1]), []).append(entry)
    if bundle.get("document_context"):
        from .document_context import shared_definitions
        for tag, rows in shared_definitions(bundle["document_context"], int(bundle.get("document_page_number") or bundle["page_number"])).items():
            # Page-local definitions take precedence, including local conflicts.
            definitions.setdefault(tag, rows)
    plan_page = bundle.get("view_family") == "plan"
    context = {"version": CLASSIFICATION_VERSION, "anchors": [], "vetoes": [],
               "mechanical_labels": [], "view_labels": [], "tag_labels": [], "definitions": definitions,
               "view_family": "plan" if plan_page else "elevation"}
    for entry in entries:
        text = entry["text"]
        is_row = bool(TAG_ROW.match(text))
        # Legend descriptions and their numbers describe the table, not a nearby
        # graphic. Only a separate detected keynote can bind their meaning.
        if is_row or entry["id"] in table_members:
            continue
        if VETO_TEXT.search(text):
            context["vetoes"].append({**entry, "veto_kind": "landscape_or_hood"})
        elif plan_page and not CANOPY_TEXT.search(text) and PLAN_VETO_TEXT.search(text):
            context["vetoes"].append({**entry, "veto_kind": "plan_projection_confuser"})
        elif CANOPY_TEXT.search(text) and not is_row:
            context["anchors"].append({**entry, "kind": "canopy_text_bound_to_projection"})
        if MECHANICAL_TEXT.search(text):
            context["mechanical_labels"].append(entry)
        if VIEW_TEXT.search(text) and not is_row:
            context["view_labels"].append(entry)
        tag = TAG_ONLY.match(text)
        if tag:
            context["tag_labels"].append({**entry, "tag": _tag_key(tag[1])})
    # Mechanical labels veto only nearby rod labels, not every rod on a sheet.
    for entry in entries:
        if entry["id"] not in table_members and not TAG_ROW.match(entry["text"]) and ROD_TEXT.search(entry["text"]) and any(
            bbox_distance(entry["bbox_pdf"], label["bbox_pdf"]) <= 3 * max(1.0, entry["bbox_pdf"][3] - entry["bbox_pdf"][1])
            for label in context["mechanical_labels"]
        ):
            context["mechanical_labels"].append(entry)
    bundle["classification_context"] = context
    return context


def _context(bundle: dict[str, Any]) -> dict[str, Any]:
    return bundle.get("classification_context") or prepare_classification_context(bundle)


def _nearest_binding(entry: dict[str, Any], candidates: list[dict[str, Any]], *, max_distance: float | None = None) -> int | None:
    bbox = entry["bbox_pdf"]
    limit = max_distance if max_distance is not None else 3 * max(1.0, bbox[3] - bbox[1])
    ranked = sorted((bbox_distance(bbox, candidate["bbox_pdf"]), index) for index, candidate in enumerate(candidates))
    if not ranked or ranked[0][0] > limit:
        return None
    # Shared labels between equally close graphics need human resolution.
    if len(ranked) > 1 and abs(ranked[0][0] - ranked[1][0]) <= 2.0:
        return None
    return ranked[0][1]


def _leader_binding(entry: dict[str, Any], candidates: list[dict[str, Any]], bundle: dict[str, Any]) -> int | None:
    bbox = entry["bbox_pdf"]
    native = [c for c in bundle.get("vector_callouts", [])
              if c["text"] == entry["text"] and bbox_distance(c["bbox_pdf"], bbox) <= 1]
    if native:
        from shapely.geometry import Polygon, box
        from .vector_callouts import callout_targets
        polygons = [Polygon(c["polygon_pdf"]) if c.get("polygon_pdf") else box(*c["bbox_pdf"]) for c in candidates]
        targets = {callout_targets(c, polygons) for c in native}
        return targets.pop() if len(targets) == 1 and None not in targets else None
    height = max(1.0, bbox[3] - bbox[1])
    lines = bundle.get("lines", [])
    # A sheet may contain 100k line segments. Only examine the local leader region.
    nearby = [line for line in lines if float(line.get("width", 1.0) or 1.0) <= 1.5 and bbox_distance(
        bbox, [min(line["x1"], line["x2"]), min(line["y1"], line["y2"]), max(line["x1"], line["x2"]), max(line["y1"], line["y2"])]) <= 240.0]
    if len(nearby) > 2000:
        return None
    endpoints = [((line["x1"], line["y1"]), (line["x2"], line["y2"])) for line in nearby]
    frontier = []
    for index, pair in enumerate(endpoints):
        for side, point in enumerate(pair):
            if bbox_distance(bbox, [*point, *point]) <= max(4.0, height * 0.5):
                frontier.append((pair[1 - side], frozenset({index}), 1))
    targets = set()
    visited = set()
    while frontier:
        point, used, depth = frontier.pop()
        marker = (round(point[0], 1), round(point[1], 1))
        if marker in visited:
            continue
        visited.add(marker)
        if len(visited) > 300:
            return None
        target = _nearest_binding({"bbox_pdf": [*point, *point]}, candidates, max_distance=5.0)
        if target is not None:
            targets.add(target)
            continue
        if depth >= 6:
            continue
        for index, pair in enumerate(endpoints):
            if index in used:
                continue
            for side, endpoint in enumerate(pair):
                if hypot(point[0] - endpoint[0], point[1] - endpoint[1]) <= 2.0:
                    frontier.append((pair[1 - side], used | {index}, depth + 1))
    return next(iter(targets)) if len(targets) == 1 else None


def bind_text_entries(entries: list[dict[str, Any]], candidates: list[dict[str, Any]], bundle: dict[str, Any]) -> dict[int, list[dict[str, Any]]]:
    bindings: dict[int, list[dict[str, Any]]] = {}
    for entry in entries:
        native_leader = any(c["text"] == entry["text"] and bbox_distance(c["bbox_pdf"], entry["bbox_pdf"]) <= 1
                            for c in bundle.get("vector_callouts", []))
        target = _leader_binding(entry, candidates, bundle) if bundle.get("lines") or native_leader else None
        method = "vector_leader"
        if target is None and not native_leader:
            target = _nearest_binding(entry, candidates)
            method = "gated_nearest"
        if target is not None:
            bindings.setdefault(target, []).append({**entry, "binding_method": method})
    return bindings


def bound_canopy_anchors(candidates: list[dict[str, Any]], bundle: dict[str, Any], features: list[dict[str, Any]] | None = None) -> dict[int, list[dict[str, Any]]]:
    context = _context(bundle)
    anchors = list(context["anchors"])
    tags = [feature for feature in (features or []) if feature.get("vision_class") == "keynote_tag"]
    for tag in context["tag_labels"]:
        # A generic tag glyph is only canopy evidence after semantic resolution.
        native_tag = any(c["text"] == tag["text"] and bbox_distance(c["bbox_pdf"], tag["bbox_pdf"]) <= 1
                         for c in bundle.get("vector_callouts", []))
        if not native_tag and not any(bbox_iou(tag["bbox_pdf"], glyph["bbox_pdf"]) > 0 or bbox_distance(tag["bbox_pdf"], glyph["bbox_pdf"]) <= 2 for glyph in tags):
            continue
        definitions = context["definitions"].get(tag["tag"], [])
        meanings = {entry["text"].casefold() for entry in definitions}
        if len(meanings) == 1 and CANOPY_TEXT.search(definitions[0]["text"]) and not VETO_TEXT.search(definitions[0]["text"]):
            anchors.append({**tag, "kind": "resolved_keynote_tag", "resolved_text": definitions[0]["text"],
                            "resolution_source": "drawing_set_table" if definitions[0].get("source_page_number") else "sheet_table",
                            "definition_bbox_pdf": definitions[0].get("bbox_pdf"),
                            "definition_source_page": definitions[0].get("source_page_number"),
                            "definition_source_sheet": definitions[0].get("source_sheet_code"),
                            "definition_source_bbox_pdf": definitions[0].get("source_bbox_pdf"),
                            **({"weak_anchor": True} if definitions[0].get("weak_anchor") else {})})
        elif not definitions and re.match(r"^(?:CAN|AW|1073)", tag["tag"]):
            anchors.append({**tag, "kind": "resolved_keynote_tag", "resolution_source": "type_prefix_prior",
                            "weak_anchor": True})
    return bind_text_entries(anchors, candidates, bundle)


def feature_vetoed(feature: dict[str, Any], bundle: dict[str, Any], features: list[dict[str, Any]]) -> bool:
    label = str(feature.get("vision_class") or "")
    if label not in {"hangar-rod", "hanger-rod", "front-hanger-rod", "side-hanger-rod", "post"}:
        return False
    if bind_text_entries(_context(bundle)["mechanical_labels"], [feature], bundle):
        return True
    box = feature["bbox_pdf"]
    width, height = max(1.0, box[2] - box[0]), max(1.0, box[3] - box[1])
    expanded = [box[0] - 0.5, box[1] - 0.5, box[2] + 0.5, box[3] + 0.5]
    for other in features:
        if other.get("vision_class") not in {"downspout", "mech_hanger_rod"}:
            continue
        veto_box = other["bbox_pdf"]
        overlap = max(0.0, min(expanded[2], veto_box[2]) - max(expanded[0], veto_box[0])) * max(0.0, min(expanded[3], veto_box[3]) - max(expanded[1], veto_box[1]))
        if overlap / (width * height) >= 0.6:
            return True
    return False


def system_view(candidate: dict[str, Any], bundle: dict[str, Any]) -> str:
    labels = _context(bundle)["view_labels"]
    ranked = sorted((bbox_distance(candidate["bbox_pdf"], label["bbox_pdf"]), index) for index, label in enumerate(labels))
    if not ranked or ranked[0][0] > 72.0:
        return "unknown"
    matches = VIEW_TEXT.findall(labels[ranked[0][1]]["text"])
    views = {"section" if value.lower() == "detail" else value.lower() for value in matches}
    return next(iter(views)) if len(views) == 1 else "unknown"


def add_system_context(candidates: list[dict[str, Any]], bundle: dict[str, Any], features: list[dict[str, Any]]) -> list[dict[str, Any]]:
    anchors = bound_canopy_anchors(candidates, bundle, features)
    vetoes = bind_text_entries(_context(bundle)["vetoes"], candidates, bundle)
    excluded_support = [feature for feature in features if feature.get("vision_class") in {"downspout", "mech_hanger_rod"}
                        or feature_vetoed(feature, bundle, features)]
    result = []
    for index, candidate in enumerate(candidates):
        if index in vetoes:
            continue
        assembly = candidate.get("assembly_diagnostics") or {}
        counts = assembly.get("assembly_role_counts") or {}
        evidence = []
        if counts.get("deck"):
            evidence.append("deck_projection")
        if counts.get("rod", 0) >= 2 or (counts.get("deck") and counts.get("rod")):
            evidence.append("rod_composition")
        if counts.get("slat"):
            evidence.append("slat_array")
        if counts.get("post") and (counts.get("deck") or counts.get("slat")):
            evidence.append("post_overhead_frame_composition")
        if not assembly:
            evidence.append("graphic_projection")
        text_anchors = anchors.get(index, [])
        evidence.extend(sorted({entry["kind"] for entry in text_anchors}))
        candidate["system_diagnostics"] = {
            "classification_version": CLASSIFICATION_VERSION, "text_anchors": text_anchors,
            "anchor_evidence": evidence, "view_type": system_view(candidate, bundle),
            "sibling_features": assembly.get("assembly_parts", []),
            "excluded_support_features": [{"vision_class": feature.get("vision_class"), "bbox_pdf": feature["bbox_pdf"]} for feature in excluded_support],
            "support_discovery_weight": 0,
        }
        result.append(candidate)
    return result
