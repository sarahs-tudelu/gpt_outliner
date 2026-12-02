from __future__ import annotations

from math import hypot
from typing import Any

from .system_context import feature_vetoed

SUPPORT_CLASSIFICATION_VERSION = "support-evidence-v2"


def _line_length(line: dict[str, Any]) -> float:
    return hypot(line["x2"] - line["x1"], line["y2"] - line["y1"])


def _line_mid_x(line: dict[str, Any]) -> float:
    return (line["x1"] + line["x2"]) / 2.0


def _verticalish(line: dict[str, Any]) -> bool:
    dx = abs(line["x2"] - line["x1"])
    dy = abs(line["y2"] - line["y1"])
    return dy >= max(8.0, dx * 1.5)


def _thin(line: dict[str, Any]) -> bool:
    return float(line.get("width", 1.0) or 1.0) <= 3.0


def _line_summary(line: dict[str, Any], kind: str) -> dict[str, Any]:
    return {
        "kind": kind,
        "x1": round(line["x1"], 2),
        "y1": round(line["y1"], 2),
        "x2": round(line["x2"], 2),
        "y2": round(line["y2"], 2),
        "length": round(_line_length(line), 2),
    }


def classify_support(candidate: dict[str, Any], bundle: dict[str, Any]) -> tuple[str, float, dict[str, Any]]:
    assembly = candidate.get("assembly_diagnostics") or {}
    context = candidate.get("system_diagnostics") or {}
    sibling_counts = assembly.get("assembly_role_counts") or {}
    frames = [part["bbox_pdf"] for part in assembly.get("assembly_parts", []) if part.get("role") in {"deck", "slat"}]
    # Classify around the projection, not the hull that already includes supports.
    bbox = ([min(box[0] for box in frames), min(box[1] for box in frames),
             max(box[2] for box in frames), max(box[3] for box in frames)] if frames else candidate["bbox_pdf"])
    x0, y0, x1, y1 = bbox
    width = max(1.0, x1 - x0)
    height = max(1.0, y1 - y0)
    tol = max(8.0, min(18.0, height * 0.75))

    rods: list[dict[str, Any]] = []
    posts: list[dict[str, Any]] = []
    wall_lines: list[dict[str, Any]] = []

    for line in bundle.get("lines", []):
        length = _line_length(line)
        if length < 12:
            continue
        lx = _line_mid_x(line)
        y_low = min(line["y1"], line["y2"])
        y_high = max(line["y1"], line["y2"])
        within_x = x0 - tol <= lx <= x1 + tol
        near_left = abs(line["x1"] - x0) <= tol and abs(line["x2"] - x0) <= tol
        near_right = abs(line["x1"] - x1) <= tol and abs(line["x2"] - x1) <= tol
        side_line = near_left or near_right
        # A wall/grid line through the projection is not two separate supports,
        # even when it crosses the interior rather than a side of the deck.
        through_projection = y_low < y0 - tol and y_high > y1 + tol
        if within_x and _verticalish(line) and _thin(line) and not through_projection:
            touches_top = abs(y_high - y0) <= tol
            extends_up = y_low < y0 - max(6.0, height * 0.25)
            if touches_top and extends_up:
                line_feature = {"vision_class": "hangar-rod", "bbox_pdf": [min(line["x1"], line["x2"]), y_low, max(line["x1"], line["x2"]), y_high]}
                if not feature_vetoed(line_feature, bundle, context.get("excluded_support_features", [])):
                    rods.append(line)

            touches_bottom = abs(y_low - y1) <= tol
            extends_down = y_high > y1 + max(6.0, height * 0.25)
            if touches_bottom and extends_down:
                line_feature = {"vision_class": "post", "bbox_pdf": [min(line["x1"], line["x2"]), y_low, max(line["x1"], line["x2"]), y_high]}
                if not feature_vetoed(line_feature, bundle, context.get("excluded_support_features", [])):
                    posts.append(line)

        vertical_overlap = min(y_high, y1 + tol) - max(y_low, y0 - tol)
        if _verticalish(line) and side_line and vertical_overlap > height * 0.4:
            if float(line.get("width", 1.0) or 1.0) >= 1.2 or length >= height:
                wall_lines.append(line)

    # Model assemblies already own spatially associated support parts. Raw PDF
    # strokes (mullions, brick joints, leaders, etc.) are only unverified hints;
    # they cannot add a competing support type or certify one when none was found.
    model_assembly = candidate.get("source") == "yolo_assembly" or bool(assembly)
    rod_count = int(sibling_counts.get("rod", 0)) if model_assembly else len(rods)
    post_count = int(sibling_counts.get("post", 0)) if model_assembly else len(posts)
    hanger_score = min(1.0, rod_count / 2.0)
    post_score = min(1.0, post_count / 2.0)
    wall_score = min(1.0, len(wall_lines) * 0.45)
    conflict = min(hanger_score, post_score)
    sam_score = float(candidate.get("sam_score") or 0.0)
    vector_score = float(candidate.get("vector_geometry_score") or 0.0)

    if rod_count and post_count:
        label = "mixed" if model_assembly else "unknown"
        evidence = max(hanger_score, post_score)
    elif post_score > 0:
        label = "post"
        evidence = post_score
    elif hanger_score > 0:
        label = "hanger-rod"
        evidence = hanger_score
    elif sibling_counts.get("strut"):
        label = "strut"
        evidence = 0.75
    elif sibling_counts.get("wall_attachment") and context.get("view_type") == "section":
        label = "cantilever"
        evidence = 0.85
    else:
        label = "unknown"
        evidence = max(0.15, wall_score)

    confidence = 0.35 + 0.28 * evidence + 0.16 * vector_score + 0.16 * sam_score + 0.08 * wall_score
    confidence -= conflict * 0.22
    confidence = max(0.05, min(0.99, confidence))
    support_scores = [float(part.get("score") or 0) for part in assembly.get("assembly_parts", [])
                      if part.get("role") in {"rod", "post", "strut", "wall_attachment"}]
    weak_support = bool(support_scores) and max(support_scores) < 0.25
    needs_review = confidence < 0.62 or conflict > 0.15 or label == "unknown" or weak_support
    support_type = {"hanger-rod": "rod_hung", "post": "post_supported", "strut": "strut_braced",
                    "cantilever": "cantilever", "mixed": "mixed_support", "unknown": "wall_borne_ambiguous"}[label]
    text_anchors = context.get("text_anchors") or []
    semantic_text = " ".join(str(anchor.get("resolved_text") or anchor.get("text") or "") for anchor in text_anchors).lower()
    if sibling_counts.get("slat"):
        system_type = ("pergola" if "pergola" in semantic_text else "trellis" if "trellis" in semantic_text
                       else "sunshade" if "sunshade" in semantic_text or "sun shade" in semantic_text else "open_frame_canopy")
        needs_review = (conflict > 0.15 or system_type == "open_frame_canopy" or label == "unknown"
                        or weak_support or bool(candidate.get("needs_review")))
    else:
        system_type = support_type
    if any(anchor.get("weak_anchor") for anchor in text_anchors):
        needs_review = True

    diagnostics = {
        **context,
        "support_classification_version": SUPPORT_CLASSIFICATION_VERSION,
        "system_type": system_type,
        "support_type": support_type,
        "support_evidence_source": "detected_parts" if model_assembly else "vector_heuristic",
        "support_evidence_low_confidence": weak_support,
        "unverified_vector_support_counts": {"rod": len(rods), "post": len(posts)},
        "support_bbox_pdf": bbox,
        "hanger_rods_detected": rod_count,
        "posts_detected": post_count,
        "cantilever_type_arbiter": "wall_attachment_section" if label == "cantilever" else None,
        "support_absence_certified": False,
        "wall_score": round(wall_score, 3),
        "support_conflict_score": round(conflict, 3),
        "sam_mask_score": round(sam_score, 3),
        "vector_geometry_score": round(vector_score, 3),
        "candidate_source": candidate.get("source"),
        "candidate_score": round(float(candidate.get("score") or 0.0), 3),
        "needs_review": needs_review,
        "support_lines": [
            *[_line_summary(line, "hanger_rod") for line in rods],
            *[_line_summary(line, "post") for line in posts],
            *[_line_summary(line, "wall") for line in wall_lines],
        ],
    }
    return label, round(confidence, 3), diagnostics


def refresh_saved_support(feature: dict[str, Any]) -> None:
    """Refresh a caller-owned result copy, never source artifacts or geometry.

    Saved assemblies retain the exact evidence needed to fix legacy labels without
    another GPU pass. Legacy vector-only/plan/manual results are left untouched.
    """
    props = feature.get("properties") or {}
    old = props.get("diagnostics") or {}
    if (props.get("manually_corrected") or old.get("support_classification_version") == SUPPORT_CLASSIFICATION_VERSION
            or old.get("candidate_source") != "yolo_assembly" or not old.get("assembly_parts")
            or old.get("view_family") == "plan" or not old.get("assembly_role_counts")):
        return
    bbox = old.get("support_bbox_pdf") or props.get("bbox_pdf")
    if not bbox or len(bbox) != 4:
        return
    candidate = {"source": "yolo_assembly", "bbox_pdf": bbox, "assembly_diagnostics": old,
                 "system_diagnostics": old, "score": props.get("confidence"),
                 "sam_score": props.get("sam_score"), "vector_geometry_score": old.get("vector_geometry_score"),
                 "needs_review": props.get("needs_review")}
    label, _, updated = classify_support(candidate, {"lines": old.get("support_lines") or []})
    updated["previous_system_type"] = props.get("system_type")
    updated["support_inference_label"] = label
    updated["needs_review"] = bool(props.get("needs_review") or updated["needs_review"])
    props.update(system_type=updated["system_type"], diagnostics=updated, needs_review=updated["needs_review"])
