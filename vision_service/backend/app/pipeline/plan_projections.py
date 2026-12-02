"""Plan-view projection proposals and their canopy identity resolution.

A plan ``projection_outline`` is a projection detector, not a canopy detector: the
same dashed outline draws balconies, overhangs and soffits. It therefore behaves
like an unresolved keynote glyph. It becomes a canopy only when its identity is
resolved by bound canopy text, a resolved canopy keynote, or (at document level)
a corroborating elevation/section canopy. Unresolved outlines are emitted as
``projection_candidate`` features that are flagged for review and never counted.

Columns and footings are confirmation-only support (zero discovery weight).
Projecting members and moment flags are the plan-side cantilever arbiter.
"""
from __future__ import annotations

import re
from typing import Any

from .coordinates import bbox_area, bbox_from_polygon, bbox_iou, pdf_to_px_bbox, rect_polygon
from .system_context import _context, bbox_distance, bind_text_entries, bound_canopy_anchors
from .vector_geometry import refine_vector_candidates

PLAN_CLASSIFICATION_VERSION = "plan-projection-v2"
PLAN_GEOMETRY_REVIEW_CONFIDENCE = 0.55
CANDIDATE_CLASS = "projection_candidate"
CANOPY_CLASS = "canopy"
MAX_PLAN_PROJECTIONS = 48

PLAN_PART_ROLES: dict[str, str] = {
    "projection_outline": "outline",
    "projecting_member": "member",
    "column_symbol": "column",
    "footing_symbol": "footing",
    "moment_flag": "moment",
    "keynote_tag": "keynote",
    "slat_array": "slat",
    "grid_bubble": "registration",
    "callout_bubble": "reference",
}
SEED_ROLES = frozenset({"outline", "slat"})
SUPPORT_ROLES = frozenset({"column", "footing"})
TYPE_ROLES = frozenset({"member", "moment"})
STRONG_IDENTITY_KINDS = frozenset({"canopy_text_bound_to_projection", "resolved_keynote_tag"})

SHEET_REFERENCE = re.compile(
    r"(?:(?P<detail>\d{1,2}|[A-Z])\s*/\s*)?(?P<sheet>[A-Z]{1,2}\s*-?\s*\d{1,3}(?:\.\d{1,2})?[A-Z]?)(?![A-Z0-9])",
    re.I,
)


def is_plan_part_class(class_name: str) -> bool:
    return class_name in PLAN_PART_ROLES


def plan_role(class_name: str) -> str | None:
    return PLAN_PART_ROLES.get(class_name)


def normalize_sheet_code(value: str) -> str:
    return re.sub(r"[\s\-_]", "", str(value or "")).upper()


def _center(bbox: list[float]) -> tuple[float, float]:
    return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)


def _inside(point: tuple[float, float], bbox: list[float], margin: float = 0.0) -> bool:
    return bbox[0] - margin <= point[0] <= bbox[2] + margin and bbox[1] - margin <= point[1] <= bbox[3] + margin


def _contains(outer: list[float], inner: list[float]) -> bool:
    return outer[0] <= inner[0] and outer[1] <= inner[1] and outer[2] >= inner[2] and outer[3] >= inner[3]


def _column_near_footprint(part: dict[str, Any], seed: dict[str, Any]) -> bool:
    frame = seed["bbox_pdf"]
    width, height = max(1.0, frame[2] - frame[0]), max(1.0, frame[3] - frame[1])
    margin = min(60.0, max(18.0, 0.2 * min(width, height)))
    return _inside(_center(part["bbox_pdf"]), frame, margin)


def _member_crosses_footprint(part: dict[str, Any], seed: dict[str, Any]) -> bool:
    frame, box = seed["bbox_pdf"], part["bbox_pdf"]
    touches = bbox_iou(frame, box) > 0.0 or bbox_distance(frame, box) <= 12.0
    return touches and not _contains(frame, box)


def _flag_near_footprint(part: dict[str, Any], seed: dict[str, Any]) -> bool:
    return bbox_distance(part["bbox_pdf"], seed["bbox_pdf"]) <= 24.0


def _footing_confirms_column(footing: dict[str, Any], column: dict[str, Any]) -> bool:
    return (
        bbox_distance(footing["bbox_pdf"], column["bbox_pdf"]) <= 18.0
        or _inside(_center(footing["bbox_pdf"]), column["bbox_pdf"], 6.0)
    )


def _part_summary(member: dict[str, Any]) -> dict[str, Any]:
    return {
        "class": member.get("vision_class"),
        "role": plan_role(str(member.get("vision_class") or "")),
        "score": round(float(member.get("score") or 0.0), 3),
        "bbox_pdf": [round(float(value), 2) for value in member.get("bbox_pdf", [])],
    }


def callout_references(bbox: list[float], parts: list[dict[str, Any]], bundle: dict[str, Any]) -> list[dict[str, Any]]:
    """Sheet/detail references carried by callout bubbles next to a footprint."""

    references: list[dict[str, Any]] = []
    texts = bundle.get("texts") or []
    for glyph in parts:
        if plan_role(str(glyph.get("vision_class") or "")) != "reference":
            continue
        glyph_box = glyph["bbox_pdf"]
        if bbox_distance(glyph_box, bbox) > 60.0:
            continue
        for entry in texts:
            text_box = entry.get("bbox")
            if not text_box or not entry.get("text"):
                continue
            if bbox_iou(text_box, glyph_box) <= 0.0 and not _contains(glyph_box, text_box):
                continue
            for match in SHEET_REFERENCE.finditer(str(entry["text"])):
                sheet = normalize_sheet_code(match.group("sheet"))
                if not re.match(r"^[A-Z]{1,2}\d", sheet):
                    continue
                references.append({
                    "sheet_code": sheet,
                    "detail": (match.group("detail") or "").upper() or None,
                    "text": " ".join(str(entry["text"]).split()),
                    "bbox_pdf": [round(float(value), 2) for value in glyph_box],
                })
    unique: dict[tuple[str, str | None], dict[str, Any]] = {}
    for reference in references:
        unique.setdefault((reference["sheet_code"], reference["detail"]), reference)
    return list(unique.values())


def assemble_plan_projections(
    part_candidates: list[dict[str, Any]],
    bundle: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Group plan detector parts into projection proposals and resolve identity."""

    parts = [
        candidate for candidate in part_candidates
        if candidate.get("source") == "yolo" and is_plan_part_class(str(candidate.get("vision_class") or ""))
    ]
    if not parts:
        return [], ["Plan projection assembly skipped because no plan part candidates were available."]

    by_role: dict[str, list[dict[str, Any]]] = {}
    for part in sorted(parts, key=lambda item: float(item.get("score") or 0.0), reverse=True):
        by_role.setdefault(plan_role(str(part.get("vision_class") or "")) or "unknown", []).append(part)
    outlines = by_role.get("outline", [])
    seeds = list(outlines)
    seeds.extend(
        slat for slat in by_role.get("slat", [])
        if not any(bbox_iou(slat["bbox_pdf"], outline["bbox_pdf"]) > 0.15 for outline in outlines)
    )
    groups: list[list[dict[str, Any]]] = [[seed] for seed in seeds]
    tests = (("column", _column_near_footprint), ("member", _member_crosses_footprint), ("moment", _flag_near_footprint))
    for role, test in tests:
        for part in by_role.get(role, []):
            eligible = [
                (bbox_distance(part["bbox_pdf"], seed["bbox_pdf"]), index)
                for index, seed in enumerate(seeds) if test(part, seed)
            ]
            if eligible:
                groups[min(eligible)[1]].append(part)
    # Footings confirm a column that already belongs to a footprint; alone they mean nothing.
    for footing in by_role.get("footing", []):
        eligible = [
            (bbox_distance(footing["bbox_pdf"], member["bbox_pdf"]), index)
            for index, members in enumerate(groups)
            for member in members
            if plan_role(str(member.get("vision_class") or "")) == "column" and _footing_confirms_column(footing, member)
        ]
        if eligible:
            groups[min(eligible)[1]].append(footing)

    candidates = [_projection_candidate(members, parts, bundle) for members in groups]
    candidates = refine_vector_candidates(candidates, bundle)
    candidates = _nms_projections(candidates)[:MAX_PLAN_PROJECTIONS]
    candidates = _add_plan_context(candidates, bundle, parts)
    unresolved = sum(1 for item in candidates if item["system_diagnostics"]["identity_state"] == "unresolved")
    attached_support = sum(
        1 for members in groups for member in members[1:]
        if plan_role(str(member.get("vision_class") or "")) in SUPPORT_ROLES
    )
    isolated_support = sum(len(by_role.get(role, [])) for role in SUPPORT_ROLES) - attached_support
    logs = [
        (
            f"Plan projection assembly produced {len(candidates)} projection proposal(s) from "
            f"{len(parts)} part candidate(s); {unresolved} unresolved (projection_candidate, review required); "
            f"{isolated_support} isolated support symbol(s) contributed no proposal."
        )
    ]
    return candidates, logs


def _projection_candidate(members: list[dict[str, Any]], parts: list[dict[str, Any]], bundle: dict[str, Any]) -> dict[str, Any]:
    seed = members[0]
    polygon = seed.get("polygon_pdf") or rect_polygon(seed["bbox_pdf"])
    if polygon[0] != polygon[-1]:
        polygon = [*polygon, polygon[0]]
    bbox_pdf = bbox_from_polygon(polygon)
    role_counts: dict[str, int] = {}
    for member in members:
        role = plan_role(str(member.get("vision_class") or "")) or "unknown"
        role_counts[role] = role_counts.get(role, 0) + 1
    label = "plan-open-frame" if role_counts.get("slat") else "plan-projection-outline"
    seed_score = float(seed.get("score") or 0.0)
    return {
        "id": "",
        "source": "plan_projection",
        "polygon_pdf": polygon,
        "bbox_pdf": bbox_pdf,
        "bbox_px": pdf_to_px_bbox(bbox_pdf, int(bundle.get("dpi") or 72)),
        "score": round(seed_score, 3),
        "sam_score": 0.0,
        "yolo_score": round(seed_score, 3),
        "vector_geometry_score": 0.0,
        "prompts_used": [label],
        "vision_class": label,
        "mask": None,
        "needs_review": False,
        "assembly_diagnostics": {
            "assembly_label": label,
            "assembly_part_count": len(members),
            "assembly_role_counts": role_counts,
            "assembly_parts": [_part_summary(member) for member in members],
            "assembly_top_part_score": round(seed_score, 3),
        },
        "plan_diagnostics": {
            "callout_references": callout_references(bbox_pdf, parts, bundle),
        },
    }


def _nms_projections(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = sorted(candidates, key=lambda item: (item.get("score", 0.0), bbox_area(item["bbox_pdf"])), reverse=True)
    kept: list[dict[str, Any]] = []
    for candidate in ordered:
        if all(bbox_iou(candidate["bbox_pdf"], other["bbox_pdf"]) < 0.5 for other in kept):
            kept.append(candidate)
    return kept


def _add_plan_context(candidates: list[dict[str, Any]], bundle: dict[str, Any], parts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    anchors = bound_canopy_anchors(candidates, bundle, parts)
    vetoes = bind_text_entries(_context(bundle)["vetoes"], candidates, bundle)
    result: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidates):
        if index in vetoes:
            continue
        text_anchors = anchors.get(index, [])
        counts = candidate["assembly_diagnostics"]["assembly_role_counts"]
        evidence = ["projection_outline" if counts.get("outline") else "slat_array"]
        if counts.get("member") or counts.get("moment"):
            evidence.append("plan_cantilever_evidence")
        evidence.extend(sorted({entry["kind"] for entry in text_anchors}))
        strong = [
            entry for entry in text_anchors
            if entry.get("kind") in STRONG_IDENTITY_KINDS and not entry.get("weak_anchor")
        ]
        weak = [entry for entry in text_anchors if entry.get("weak_anchor")]
        if any(entry.get("kind") == "canopy_text_bound_to_projection" for entry in strong):
            identity_state = "text_bound"
        elif strong:
            identity_state = "keynote_resolved"
        elif weak:
            identity_state = "weak"
        else:
            identity_state = "unresolved"
        candidate["system_diagnostics"] = {
            "classification_version": PLAN_CLASSIFICATION_VERSION,
            "text_anchors": text_anchors,
            "anchor_evidence": evidence,
            "view_type": "plan",
            "sibling_features": candidate["assembly_diagnostics"]["assembly_parts"],
            "identity_state": identity_state,
            "identity_sources": sorted({
                str(entry.get("resolution_source") or entry.get("kind")) for entry in text_anchors
            }),
            "callout_references": candidate["plan_diagnostics"]["callout_references"],
            "support_discovery_weight": 0,
        }
        result.append(candidate)
    return result


def classify_plan_projection(candidate: dict[str, Any], bundle: dict[str, Any]) -> tuple[str, float, dict[str, Any]]:
    """Return (feature class, confidence, diagnostics) for one plan projection proposal."""

    context = candidate.get("system_diagnostics") or {}
    assembly = candidate.get("assembly_diagnostics") or {}
    counts = assembly.get("assembly_role_counts") or {}
    identity_state = str(context.get("identity_state") or "unresolved")
    text_anchors = context.get("text_anchors") or []
    semantic_text = " ".join(
        str(anchor.get("resolved_text") or anchor.get("text") or "") for anchor in text_anchors
    ).lower()

    review_reasons: list[str] = []
    if identity_state == "unresolved":
        review_reasons.append("identity_unresolved")
    elif identity_state == "weak":
        review_reasons.append("identity_weak")
    if any(anchor.get("weak_anchor") for anchor in text_anchors):
        review_reasons.append("weak_anchor")

    has_column = bool(counts.get("column"))
    has_cantilever_cue = bool(counts.get("member") or counts.get("moment"))
    if counts.get("slat"):
        system_type = (
            "pergola" if "pergola" in semantic_text
            else "trellis" if "trellis" in semantic_text
            else "sunshade" if "sunshade" in semantic_text or "sun shade" in semantic_text
            else "open_frame_canopy"
        )
        type_evidence: str | None = "slat_array"
    elif has_column and has_cantilever_cue:
        system_type = "mixed_support"
        type_evidence = "conflict"
        review_reasons.append("support_conflict")
    elif has_cantilever_cue:
        system_type = "cantilever"
        type_evidence = "projecting_member" if counts.get("member") else "moment_flag"
    elif has_column:
        system_type = "post_supported"
        type_evidence = "column_symbol" + ("+footing_symbol" if counts.get("footing") else "")
    else:
        system_type = "wall_borne_ambiguous"
        type_evidence = None
        review_reasons.append("type_undetermined")
    if system_type == "open_frame_canopy":
        review_reasons.append("open_frame_type_unresolved")

    identity_score = {"text_bound": 1.0, "keynote_resolved": 1.0, "weak": 0.5}.get(identity_state, 0.0)
    seed_score = float(candidate.get("yolo_score") or candidate.get("score") or 0.0)
    # Text resolves identity, and support resolves type; neither validates the
    # detected footprint. Match the existing elevation YOLO review floor.
    if seed_score < PLAN_GEOMETRY_REVIEW_CONFIDENCE:
        review_reasons.append("projection_geometry_low_confidence")
    type_bonus = 0.15 if type_evidence and type_evidence != "conflict" else 0.0
    confidence = max(0.05, min(0.99, 0.25 + 0.35 * identity_score + type_bonus + 0.25 * seed_score))
    label = CANOPY_CLASS if identity_state in {"text_bound", "keynote_resolved", "weak"} else CANDIDATE_CLASS
    needs_review = bool(review_reasons) or bool(candidate.get("needs_review"))

    diagnostics = {
        **context,
        "system_type": system_type,
        "type_evidence": type_evidence,
        "cantilever_type_arbiter": "plan_evidence" if system_type == "cantilever" else None,
        "support_absence_certified": False,
        "cross_view_required": label == CANDIDATE_CLASS or system_type == "wall_borne_ambiguous",
        "review_reasons": review_reasons,
        "candidate_source": candidate.get("source"),
        "candidate_score": round(seed_score, 3),
        "geometry_confidence": round(seed_score, 3),
        "geometry_review_threshold": PLAN_GEOMETRY_REVIEW_CONFIDENCE,
        "needs_review": needs_review,
        "plan_role_counts": counts,
    }
    return label, round(confidence, 3), diagnostics
