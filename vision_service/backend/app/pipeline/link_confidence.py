"""How far to trust the deterministic canopy links, and when to call the audit.

Two things can go wrong: a join can be wrong, and links can be missing. The first
is judged per physical canopy from the weakest join that holds it together; the
second from coverage, because a canopy is normally drawn on a plan and at least
one elevation, so a view left with no partner is a probable missed link. When
either falls below its threshold the drawing set is handed to the model-driven
browser audit, with the canopies and views that need it listed as targets.

Scores are priors, checked against human-confirmed links (see
``scripts/evaluate_link_set.py``); they are not probabilities.
"""
from __future__ import annotations

from typing import Any

CONFIDENCE_VERSION = "link-confidence-v3"
# Strength of each join method when it is the weakest link of a canopy.
METHOD_STRENGTH = {
    "cross_view_identifier": 0.95,
    "cross_view_location": 0.55,
    "cross_view_callout": 0.9,
    "cross_view_grid": 0.9,
    "cross_view_grid_weak": 0.7,
    "cross_view_pattern": 0.8,
    "cross_view_pattern_weak": 0.6,
    "cross_view_end_on": 0.65,
    "cross_plan_stack": 0.65,
    "cross_view_face": 0.5,
    "cross_view_singleton": 0.4,
}
CANOPY_THRESHOLD = 0.6        # a linked canopy below this goes to the audit
COVERAGE_THRESHOLD = 0.6      # below this share of linked canopy views, audit the whole set
TRUSTED_COVERAGE = 0.85       # at or above this, with no weak canopy, skip the audit
PENALTIES = {"cross_view_dimension_conflict": 0.3, "cross_view_support_conflict": 0.1,
             "plan_repeat_unverified": 0.15}


def edge_strength(edge: dict[str, Any]) -> float:
    method = edge["method"]
    if method in {"cross_view_grid", "cross_view_pattern"} and edge.get("weak"):
        method += "_weak"
    return METHOD_STRENGTH.get(method, 0.5)


def canopy_confidence(edges: list[dict[str, Any]], reasons: set[str]) -> dict[str, Any]:
    """Weakest join, raised slightly when independent methods agree, lowered by conflicts."""
    if not edges:
        return {"score": None, "level": "unlinked", "basis": []}
    strengths = [edge_strength(edge) for edge in edges]
    score = min(strengths)
    if len({edge["method"] for edge in edges}) > 1:
        score = min(1.0, score + 0.05)
    score -= sum(penalty for reason, penalty in PENALTIES.items() if reason in reasons)
    score = round(max(0.0, score), 3)
    level = "high" if score >= 0.85 else "medium" if score >= CANOPY_THRESHOLD else "low"
    # A pattern edge is an identity hypothesis. Other edges elsewhere in the
    # group do not independently verify that correspondence.
    return {"score": score, "level": level, "basis": sorted({edge["method"] for edge in edges}),
            "requires_identity_audit": any(edge["method"] == "cross_view_pattern" for edge in edges)}


def document_confidence(systems: list[dict[str, Any]], views_total: int, views_linked: int,
                        unresolved_plan_outlines: int) -> dict[str, Any]:
    """Whether the set's links can skip the audit, need a targeted one, or a full one.

    ``full``: coverage below COVERAGE_THRESHOLD or no link at all. ``targeted``: some
    canopies are weakly linked or unlinked; only those go to the audit. ``none``:
    coverage at least TRUSTED_COVERAGE and every linked canopy above the threshold.
    """
    coverage = views_linked / views_total if views_total else 1.0
    weak = [s for s in systems if (s.get("confidence") or {}).get("score") is not None
            and (s["confidence"]["score"] < CANOPY_THRESHOLD or s["confidence"].get("requires_identity_audit"))]
    unlinked = [s for s in systems if (s.get("confidence") or {}).get("level") == "unlinked"]
    reasons = []
    if not views_total:
        reasons.append("no_canopy_views")
    if unlinked:
        reasons.append("unlinked_canopies")
    if unresolved_plan_outlines:
        reasons.append("unresolved_plan_outlines")
    if views_total and coverage < TRUSTED_COVERAGE:
        reasons.append("low_link_coverage" if coverage < COVERAGE_THRESHOLD else "partial_link_coverage")
    if weak:
        reasons.append("weak_canopy_links")
    if weak and len(weak) + len(unlinked) == len(systems):
        # There is no verified subset to exclude. A truncated target instruction
        # must not hide the remaining groups when every system needs identity QA.
        reasons.append("no_trusted_links")
    if views_total >= 2 and views_linked == 0:
        reasons.append("no_links_found")
    level = ("full" if any(r in reasons for r in ("low_link_coverage", "no_links_found", "no_canopy_views", "no_trusted_links"))
             else "targeted" if reasons else "none")
    linked_scores = [s["confidence"]["score"] for s in systems if (s.get("confidence") or {}).get("score") is not None]
    score = round(min([coverage] + linked_scores), 3) if views_total else 1.0
    result = {"version": CONFIDENCE_VERSION, "score": score, "coverage": round(coverage, 3),
            "views": views_total, "views_linked": views_linked, "unresolved_plan_outlines": unresolved_plan_outlines,
            "audit": level, "audit_recommended": level != "none", "reasons": reasons,
            "trusted_canopies": [s["system_id"] for s in systems if s not in weak and s not in unlinked],
            "audit_targets": [_target(s, "weak_link") for s in weak] + [_target(s, "unlinked") for s in unlinked],
            "thresholds": {"canopy": CANOPY_THRESHOLD, "coverage": COVERAGE_THRESHOLD, "trusted_coverage": TRUSTED_COVERAGE}}
    if level == "targeted":
        result["audit_instruction"] = audit_instruction(result)
    return result


def _target(system: dict[str, Any], why: str) -> dict[str, Any]:
    return {"system_id": system["system_id"], "why": why,
            "views": [{"page_number": v["page_number"], "sheet_code": v.get("sheet_code"), "feature_id": v["feature_id"],
                       "view": (v.get("drawing_view") or {}).get("title"), "family": v.get("drawing_family", v.get("view_family"))}
                      for v in system.get("views") or []]}


def audit_instruction(confidence: dict[str, Any], limit: int = 3800) -> str:
    """Scope for a targeted browser audit: which canopies to link and measure."""
    lines = [f"The drawings already link {len(confidence.get('trusted_canopies') or [])} canopies with corroborated evidence; "
             "do not re-measure those. Find the other views of, link and measure only these canopies:"]
    for target in confidence.get("audit_targets") or []:
        where = "; ".join((f"sheet {v['sheet_code']}" if v.get("sheet_code") else f"original page {v['page_number']}")
                          + (f" ({v['view']})" if v.get("view") else "") for v in target["views"])
        why = {"unlinked": "no other view found", "weak_link": "link uncertain",
               "typical_dimension_inferred": "confirm " + "/".join(target.get("roles") or ["projection"]) + " only"}[target["why"]]
        lines.append(f"- {target['system_id']} ({why}): {where}")
    text = "\n".join(lines)
    return text if len(text) <= limit else text[:limit - 20] + "\n- (list truncated)"


def add_inferred_dimension_targets(confidence: dict[str, Any], systems: list[dict[str, Any]]) -> None:
    """When an audit runs anyway, ask it to confirm projections that were only inferred
    from the set's typical section. Inference alone never triggers an audit."""
    if confidence.get("audit") == "none":
        return
    listed = {t["system_id"] for t in confidence.get("audit_targets") or []}
    for system in systems:
        inferred = [role for role, item in (system.get("typical_dimensions") or {}).items()
                    if item.get("source") in {"typical_section_inferred", "repeated_plan_projection_inferred"}]
        if inferred and system["system_id"] not in listed:
            confidence["audit_targets"].append({**_target(system, "typical_dimension_inferred"), "roles": inferred})
    if confidence.get("audit") == "targeted":
        confidence["audit_instruction"] = audit_instruction(confidence)
