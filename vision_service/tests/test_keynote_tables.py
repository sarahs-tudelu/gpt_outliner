"""Split PDF text columns must retain legend semantics and source coordinates."""
import copy

import pytest

from app.pipeline.document_context import describe_page, shared_definitions
from app.pipeline.system_context import bound_canopy_anchors, prepare_classification_context


@pytest.fixture
def legend():
    # Observed displayed coordinates, A-401/source PDF page 20 (rotated PDF).
    return [
        {"text": "KEY NOTE", "bbox": [105.30, 2140.43, 161.95, 2154.57]},
        {"text": "DESCRIPTION", "bbox": [448.51, 2140.43, 525.05, 2154.57]},
        {"text": "1", "bbox": [91.86, 2174.99, 98.21, 2189.13]},
        {"text": "SPECIALTY STUCCO - MASTER BUILDERS / ALUMINA / PERLINO",
         "bbox": [180.72, 2174.99, 525.68, 2189.13]},
        {"text": "2", "bbox": [91.86, 2192.21, 98.21, 2206.35]},
        {"text": "CANOPY - PREFAB ALUMINUM / FINISH COLOR: BLACK",
         "bbox": [180.72, 2192.21, 477.33, 2206.35]},
        {"text": "3", "bbox": [91.86, 2209.49, 98.21, 2223.63]},
        {"text": "SPECIALTY STUCCO - MASTER BUILDERS / ALUMINA / BLACK",
         "bbox": [180.72, 2209.49, 577.32, 2223.63]},
    ]


def test_split_legend_cannot_identify_nearby_graphic_even_with_a_legend_tag(legend):
    bundle = {"texts": legend, "view_family": "plan"}
    context = prepare_classification_context(bundle)
    # Actual false proposal beside the legend, plus a proposal at its number.
    proposals = [{"bbox_pdf": [428.20, 2181.33, 636.76, 2233.20]},
                 {"bbox_pdf": [85, 2207, 110, 2230]}]
    assert context["anchors"] == []
    assert context["tag_labels"] == []
    assert context["definitions"]["2"][0]["definition_method"] == "aligned_keynote_table"
    assert bound_canopy_anchors(proposals, bundle, [{"vision_class": "keynote_tag", "bbox_pdf": legend[4]["bbox"]}]) == {}


def test_separate_detected_keynote_resolves_split_definition(legend):
    tag_box = [700, 1500, 710, 1514]
    bundle = {"texts": [*legend, {"text": "2", "bbox": tag_box}], "view_family": "plan"}
    candidates = [{"bbox_pdf": [700, 1520, 800, 1540]}]
    assert bound_canopy_anchors(candidates, bundle) == {}
    bindings = bound_canopy_anchors(candidates, bundle, [{"vision_class": "keynote_tag", "bbox_pdf": tag_box}])
    anchor = bindings[0][0]
    assert anchor["resolution_source"] == "sheet_table"
    assert anchor["resolved_text"] == "2 CANOPY - PREFAB ALUMINUM / FINISH COLOR: BLACK"
    assert anchor["bbox_pdf"] == tag_box


def test_no_header_or_isolated_number_does_not_reclassify_a_drawing_note(legend):
    for texts in (legend[2:], legend[:2] + legend[4:6]):
        context = prepare_classification_context({"texts": texts})
        assert not context["definitions"]
        assert len(context["anchors"]) == 1


def test_row_spacing_stops_table_before_an_unrelated_note(legend):
    texts = [*legend, {"text": "4", "bbox": [92, 2400, 98, 2414]},
             {"text": "CANOPY ABOVE", "bbox": [181, 2400, 277, 2414]}]
    context = prepare_classification_context({"texts": texts})
    assert "4" not in context["definitions"]
    assert [entry["text"] for entry in context["anchors"]] == ["CANOPY ABOVE"]


def test_split_table_survives_document_context_without_spatial_transplant(legend):
    page = describe_page({"texts": legend, "page_number": 20, "page_width": 3456, "page_height": 2592})
    shared = shared_definitions({"pages": [page]}, 1)
    assert shared["2"][0]["source_page_number"] == 20
    assert shared["2"][0]["source_bbox_pdf"] == [91.86, 2192.21, 477.33, 2206.35]
    assert "bbox_pdf" not in shared["2"][0]
    # Reusing page labels must not restore the legend's direct spatial anchor.
    assert prepare_classification_context({"texts": page["labels"]})["anchors"] == []
    altered = copy.deepcopy(page)
    altered["page_number"] = 21
    for label in altered["labels"]:
        if label["text"].startswith("2 "):
            label["text"] = "2 WINDOW"
    assert "2" not in shared_definitions({"pages": [page, altered]}, 1)


def test_scanned_split_table_keeps_weak_evidence(legend):
    legend[4]["source"] = "luna_vision"
    context = prepare_classification_context({"texts": legend})
    assert context["definitions"]["2"][0]["weak_anchor"]
    page = describe_page({"texts": legend, "page_number": 20, "page_width": 3456, "page_height": 2592})
    assert shared_definitions({"pages": [page]}, 1)["2"][0]["weak_anchor"]
