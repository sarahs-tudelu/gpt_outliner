from __future__ import annotations

from app.pipeline.document_composer import DOCUMENT_COMPOSITION_VERSION, compose_document


def feature(feature_id, klass, *, system_type="wall_borne_ambiguous", identity_state="unresolved",
            reasons=None, references=(), face=None):
    if reasons is None:
        reasons = ["identity_unresolved", "type_undetermined"] if klass == "projection_candidate" else []
    properties = {
        "class": klass, "system_type": system_type, "needs_review": bool(reasons),
        "diagnostics": {
            "identity_state": identity_state, "review_reasons": list(reasons),
            "callout_references": [{"sheet_code": ref} for ref in references],
            "view_type": "plan" if klass == "projection_candidate" or identity_state != "n/a" else "elevation",
        },
    }
    if face:
        properties["face"] = face
    return {"type": "Feature", "id": feature_id, "properties": properties}


def elevation_canopy(feature_id, system_type="rod_hung"):
    return {"type": "Feature", "id": feature_id,
            "properties": {"class": "canopy", "system_type": system_type, "needs_review": False,
                           "diagnostics": {"view_family": "elevation", "system_type": system_type}}}


def plan_page(number, features, **extra):
    return {"page_number": number, "view_family": "plan", "features": features, **extra}


def elevation_page(number, features, **extra):
    return {"page_number": number, "view_family": "elevation", "features": features, **extra}


def test_plan_only_document_yields_zero_canopies():
    result = compose_document([
        plan_page(3, [feature("det-001", "projection_candidate"), feature("det-002", "projection_candidate")]),
        plan_page(4, [feature("det-001", "projection_candidate")]),
    ])
    assert result["summary"]["plan_canopies"] == 0
    assert result["summary"]["projection_candidates"] == 3
    for page in result["pages"]:
        for item in page["features"]:
            assert item["properties"]["class"] == "projection_candidate"
            assert item["properties"]["needs_review"]
            assert item["properties"]["diagnostics"]["cross_view_candidates"] == []


def test_callout_reference_to_sheet_with_canopy_resolves_and_transfers_type():
    result = compose_document([
        elevation_page(13, [elevation_canopy("det-001", "rod_hung")], sheet_code="A-5.1"),
        plan_page(8, [feature("det-001", "projection_candidate", references=["A5.1"])], sheet_code="A1.1"),
    ], document_id="doc")
    assert result["document_id"] == "doc"
    assert result["composition_version"] == DOCUMENT_COMPOSITION_VERSION
    resolved = result["pages"][1]["features"][0]["properties"]
    assert resolved["class"] == "canopy"
    assert resolved["system_type"] == "rod_hung"
    assert resolved["needs_review"] is False
    assert resolved["diagnostics"]["identity_state"] == "cross_view"
    assert resolved["diagnostics"]["identity_sources"] == ["cross_view_callout"]
    assert resolved["diagnostics"]["type_source"] == "cross_view"
    assert result["resolutions"][0]["method"] == "cross_view_callout"
    assert result["summary"]["plan_canopies"] == 1


def test_cross_view_identity_resolution_preserves_projection_geometry_review():
    result = compose_document([
        elevation_page(13, [elevation_canopy("det-001", "rod_hung")], sheet_code="A-5.1"),
        plan_page(8, [feature("det-001", "projection_candidate", references=["A5.1"],
            reasons=["identity_unresolved", "type_undetermined", "projection_geometry_low_confidence"])]),
    ])
    resolved = result["pages"][1]["features"][0]["properties"]
    assert resolved["class"] == "canopy" and resolved["system_type"] == "rod_hung"
    assert resolved["diagnostics"]["identity_state"] == "cross_view"
    assert resolved["needs_review"]
    assert "projection_geometry_low_confidence" in resolved["diagnostics"]["review_reasons"]


def test_face_match_resolves_candidate_but_keeps_identity_in_review():
    result = compose_document([
        elevation_page(13, [elevation_canopy("det-001", "post_supported")], faces=["North", "west"]),
        plan_page(8, [feature("det-001", "projection_candidate", face="north")]),
    ])
    resolved = result["pages"][1]["features"][0]["properties"]
    assert resolved["class"] == "canopy"
    assert resolved["diagnostics"]["identity_sources"] == ["cross_view_face"]
    assert resolved["system_type"] == "post_supported"
    assert resolved["needs_review"]
    assert "cross_view_weak" in resolved["diagnostics"]["review_reasons"]


def test_singleton_match_is_weak_and_stays_in_review():
    result = compose_document([
        elevation_page(13, [elevation_canopy("det-001", "rod_hung")]),
        plan_page(8, [feature("det-001", "projection_candidate")]),
    ])
    resolved = result["pages"][1]["features"][0]["properties"]
    assert resolved["class"] == "canopy"
    assert resolved["diagnostics"]["identity_sources"] == ["cross_view_singleton"]
    assert "cross_view_weak" in resolved["diagnostics"]["review_reasons"]
    assert resolved["needs_review"]


def test_multiple_candidates_are_not_resolved_by_count():
    result = compose_document([
        elevation_page(13, [elevation_canopy("det-001")]),
        plan_page(8, [feature("det-001", "projection_candidate"), feature("det-002", "projection_candidate")]),
    ])
    for item in result["pages"][1]["features"]:
        assert item["properties"]["class"] == "projection_candidate"
        assert len(item["properties"]["diagnostics"]["cross_view_candidates"]) == 1
    assert result["summary"]["plan_canopies"] == 0


def test_unreferenced_plan_canopy_does_not_inherit_type_from_unrelated_elevations():
    result = compose_document([
        elevation_page(13, [elevation_canopy("det-001", "post_supported"), elevation_canopy("det-002", "post_supported")]),
        plan_page(8, [feature("det-001", "canopy", identity_state="text_bound", reasons=["type_undetermined"])]),
    ])
    resolved = result["pages"][1]["features"][0]["properties"]
    assert resolved["system_type"] == "wall_borne_ambiguous"
    assert resolved["needs_review"] is True
    assert resolved["diagnostics"]["identity_sources"] == []


def test_conflicting_elevation_types_do_not_transfer():
    result = compose_document([
        elevation_page(13, [elevation_canopy("det-001", "rod_hung"), elevation_canopy("det-002", "post_supported")]),
        plan_page(8, [feature("det-001", "canopy", identity_state="text_bound", reasons=["type_undetermined"])]),
    ])
    resolved = result["pages"][1]["features"][0]["properties"]
    assert resolved["system_type"] == "wall_borne_ambiguous"
    assert resolved["needs_review"]


def test_auto_family_is_derived_from_feature_diagnostics():
    result = compose_document([
        {"page_number": 13, "view_family": "auto", "features": [elevation_canopy("det-001")]},
        {"page_number": 8, "view_family": "auto", "features": [feature("det-001", "projection_candidate")]},
    ])
    assert [page["view_family"] for page in result["pages"]] == ["elevation", "plan"]
    assert result["summary"]["elevation_systems"] == 1
