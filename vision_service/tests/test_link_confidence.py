from app.pipeline.document_composer import compose_document
from app.pipeline.link_confidence import audit_instruction, canopy_confidence, document_confidence
from app.pipeline.pattern_registration import fit_pattern
from test_plan_levels import _node, _pages, _reg


def _system(system_id, score, level, views=1):
    return {"system_id": system_id, "confidence": {"score": score, "level": level},
            "views": [{"page_number": 3, "sheet_code": "A201", "feature_id": f"{system_id}-{i}", "drawing_view": {"title": "SOUTH ELEVATION"},
                       "drawing_family": "elevation"} for i in range(views)]}


def test_canopy_confidence_is_its_weakest_join():
    strong = canopy_confidence([{"method": "cross_view_grid", "weak": False}], set())
    assert strong["score"] == 0.9 and strong["level"] == "high"
    mixed = canopy_confidence([{"method": "cross_view_grid", "weak": False}, {"method": "cross_view_end_on", "weak": True}], set())
    assert mixed["score"] == 0.7 and mixed["level"] == "medium"
    conflicted = canopy_confidence([{"method": "cross_view_grid", "weak": False}], {"cross_view_dimension_conflict"})
    assert conflicted["score"] == 0.6
    assert canopy_confidence([], set())["level"] == "unlinked"


def test_document_levels_none_targeted_full():
    trusted = [_system("a", 0.9, "high", 2), _system("b", 0.8, "medium", 2)]
    assert document_confidence(trusted, 10, 9, 0)["audit"] == "none"
    partial = document_confidence(trusted + [_system("c", None, "unlinked")], 10, 7, 1)
    assert partial["audit"] == "targeted" and [t["system_id"] for t in partial["audit_targets"]] == ["c"]
    weak = document_confidence(trusted + [_system("d", 0.4, "low", 2)], 10, 10, 0)
    assert weak["audit"] == "targeted" and weak["audit_targets"][0]["why"] == "weak_link"
    assert document_confidence([_system("e", None, "unlinked")], 6, 0, 3)["audit"] == "full"
    text = audit_instruction(partial)
    assert "2 canopies" in text and "c (no other view found): sheet A201 (SOUTH ELEVATION)" in text
    assert partial["audit_instruction"] == text


def test_composition_reports_link_confidence():
    outline = _node("p1", 1, "plan", "projection_candidate", grid=[_reg(1)])
    view = _node("e1", 2, "elevation", "canopy", grid=[_reg(1)], view="SOUTH ELEVATION")
    lonely = _node("e2", 2, "elevation", "canopy", grid=[], view="NORTH ELEVATION")
    result = compose_document(_pages({1: ("plan", [outline]), 2: ("elevation", [view, lonely])}))
    confidence = result["link_confidence"]
    assert confidence["views"] == 3 and confidence["views_linked"] == 2
    assert confidence["audit"] == "targeted" and "partial_link_coverage" in confidence["reasons"]
    linked = next(s for s in result["canopy_systems"] if len(s["views"]) == 2)
    assert linked["confidence"]["level"] == "high"


def test_no_detections_or_small_unlinked_remainder_never_skips_audit():
    assert document_confidence([], 0, 0, 0)["audit"] == "full"
    trusted = [_system("good", 0.95, "high", 18)]
    assert document_confidence(trusted + [_system("missed", None, "unlinked")], 19, 18, 0)["audit"] == "targeted"
    assert document_confidence(trusted, 18, 18, 1)["audit"] != "none"


def test_pattern_fit_needs_three_canopies_or_a_scale_check():
    elevation = [(100, 190), (300, 390), (520, 640)]
    plan = [(150, 240), (350, 440), (570, 690), (900, 990)]
    fit = fit_pattern(elevation, plan)
    assert fit["support"] == 3 and abs(fit["slope"] - 1) < 1e-6
    pair = [elevation[0], elevation[2]]  # unequal widths, so not symmetric
    assert fit_pattern(pair, plan) is None
    assert fit_pattern(pair, plan, slope_hint=1.0)["support"] == 2
    assert fit_pattern(elevation[:2], plan, slope_hint=1.0) is None  # two equal canopies: mirror-ambiguous
    # Evenly spaced equal canopies fit both ways with opposite pairings: refuse.
    even = [(100, 190), (300, 390), (500, 590)]
    assert fit_pattern(even, [(-590, -500), (-390, -300), (-190, -100)]) is None
    uneven = [(100, 190), (300, 340), (600, 700)]
    mirrored = fit_pattern(uneven, [(-700, -600), (-340, -300), (-190, -100)])
    assert mirrored["slope"] < 0 and mirrored["support"] == 3
