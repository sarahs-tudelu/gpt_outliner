"""Mixed-sheet evidence must supplement elevations without inventing joins."""
from copy import deepcopy

import pytest

from app.api import routes
from app.models import DocumentComposeRequest
from app.pipeline.document_composer import compose_document
from app.pipeline.document_context import resolve_document_keynotes


def graphic(name, family, viewport=None, view_id=None, identifier=None, detail=None):
    bbox = [10, 10, 50, 30] if family == "plan" else [10, 210, 50, 230]
    return {"type": "Feature", "id": name, "properties": {
        "class": "projection_candidate" if family == "plan" else "canopy", "bbox_pdf": bbox,
        "system_type": "wall_borne_ambiguous" if family == "plan" else "post_supported",
        "needs_review": family == "plan", "diagnostics": {
            "view_family": family, "view_id": view_id, "view_bbox_pdf": viewport,
            "canopy_identifiers": [identifier] if identifier else [], "detail_numbers": [detail] if detail else [],
            "review_reasons": ["identity_unresolved", "type_undetermined"] if family == "plan" else []}}}


def pair(identifier="CAN1"):
    return [graphic("plan", "plan", [0, 0, 100, 100], "roof-plan", identifier, "2"),
            graphic("elevation", "elevation", [0, 200, 100, 300], "elevation", identifier, "3")]


def sheet(features, family="elevation"):
    return {"page_number": 20, "sheet_code": "A-401", "view_family": family, "features": features}


@pytest.mark.parametrize("family", ["elevation", "plan", "auto", "mixed"])
def test_mixed_sheet_keeps_each_graphics_family_without_weak_same_sheet_match(family):
    features = pair(None)
    original = deepcopy(features)
    result = compose_document([sheet(features, family)])
    assert features == original  # composition cannot mutate source inference
    assert result["summary"] == {"elevation_systems": 1, "plan_canopies": 0, "projection_candidates": 1,
                                  "cross_view_resolutions": 0, "plan_pages": 1}
    assert result["pages"][0]["features"][0]["properties"]["class"] == "projection_candidate"
    assert result["canopy_systems"][0]["views"][0]["view_family"] == "elevation"


def test_same_sheet_distinct_views_resolve_unique_identifier_once():
    request = DocumentComposeRequest.model_validate({"pages": [sheet(pair(), "mixed")]})
    result = routes.compose_document_results(request)
    assert result["system_summary"]["physical_canopy_systems"] == 1
    assert result["summary"]["elevation_systems"] == result["summary"]["plan_canopies"] == 1
    assert {view["view_family"] for view in result["canopy_systems"][0]["views"]} == {"plan", "elevation"}
    assert result["resolutions"][0]["method"] == "cross_view_identifier"
    assert result["pages"][0]["features"][0]["properties"]["system_type"] == "post_supported"
    assert all(view["system_type"] == "post_supported" for view in result["canopy_systems"][0]["views"])


@pytest.mark.parametrize("invalid", ["missing", "same_id", "overlap", "outside", "nan", "duplicate_identity"])
def test_same_sheet_identifier_cannot_bypass_ambiguous_or_invalid_view_geometry(invalid):
    features = pair()
    target = features[1]["properties"]["diagnostics"]
    if invalid == "missing":
        target.pop("view_bbox_pdf")
    elif invalid == "same_id":
        target["view_id"] = "roof-plan"
    elif invalid == "overlap":
        target["view_bbox_pdf"] = [0, 0, 100, 300]
    elif invalid == "outside":
        target["view_bbox_pdf"] = [0, 250, 100, 300]
    elif invalid == "nan":
        target["view_bbox_pdf"][0] = float("nan")
    elif invalid == "duplicate_identity":
        duplicate = deepcopy(features[0])
        duplicate["id"] = "second-plan"
        features.append(duplicate)
    result = compose_document([sheet(features)])
    assert result["summary"]["plan_canopies"] == 0
    assert not result["resolutions"]


@pytest.mark.parametrize("reference, expected", [
    ({"sheet_code": "A401", "detail_number": "3"}, 1),
    ({"sheet_code": "A401", "detail_number": "4"}, 0),
    ({"sheet_code": "A401"}, 0),
])
def test_same_sheet_callout_needs_exact_detail_in_a_distinct_view(reference, expected):
    features = pair(None)
    features[0]["properties"]["diagnostics"]["callout_references"] = [reference]
    result = compose_document([sheet(features)])
    assert result["summary"]["plan_canopies"] == expected


def test_same_sheet_face_does_not_resolve_a_plan_even_with_distinct_view_bounds():
    features = pair(None)
    for item in features:
        item["properties"]["diagnostics"]["face"] = "north"
    assert compose_document([sheet(features)])["summary"]["plan_canopies"] == 0


def test_same_sheet_unbounded_views_cannot_join_through_another_page():
    features = pair()
    for item in features:
        item["properties"]["diagnostics"].pop("view_bbox_pdf")
    other = sheet([graphic("other", "elevation", identifier="CAN1")])
    other["page_number"] = 21
    result = compose_document([sheet(features), other])
    assert not any(len([view for view in system["views"] if view["page_number"] == 20]) > 1
                   for system in result["canopy_systems"])


def test_mixed_sheet_plan_keynote_resolution_preserves_plan_identity():
    features = pair(None)
    page = sheet(features)
    page.update(labels=[{"text": "12", "bbox": [15, 31, 29, 41], "source": "pdf_text"}],
                keynote_tags=[{"vision_class": "keynote_tag", "bbox_pdf": [15, 31, 29, 41]}])
    legend = {"page_number": 30, "view_family": "elevation", "features": [],
              "labels": [{"text": "12 - POST SUPPORTED CANOPY", "bbox": [300, 200, 450, 215], "source": "pdf_text"}]}
    resolve_document_keynotes([page, legend])
    properties = features[0]["properties"]
    assert properties["class"] == "canopy"
    assert properties["diagnostics"]["view_family"] == "plan"
    assert properties["diagnostics"]["identity_state"] == "keynote_resolved"
    assert properties["diagnostics"]["text_anchors"][0]["definition_source_page"] == 30


def test_mixed_family_keynote_binding_still_rejects_equal_distance_graphics():
    features = pair(None)
    features[1]["properties"]["bbox_pdf"] = features[0]["properties"]["bbox_pdf"][:]
    page = sheet(features)
    page.update(labels=[{"text": "12", "bbox": [15, 31, 29, 41], "source": "pdf_text"}],
                keynote_tags=[{"vision_class": "keynote_tag", "bbox_pdf": [15, 31, 29, 41]}])
    legend = {"page_number": 30, "view_family": "elevation", "features": [],
              "labels": [{"text": "12 - CANOPY", "bbox": [300, 200, 450, 215], "source": "pdf_text"}]}
    resolve_document_keynotes([page, legend])
    assert features[0]["properties"]["class"] == "projection_candidate"
    assert not features[1]["properties"]["diagnostics"].get("document_keynote_resolution")
