from __future__ import annotations

import json

import pytest

from app.pipeline.assemblies import assemble_canopy_parts
from app.pipeline.coordinates import rect_polygon
from app.pipeline.runner import _classified_detection
from app.pipeline.system_context import CLASSIFICATION_VERSION, bound_canopy_anchors, prepare_classification_context


def part(label, bbox, score=0.82):
    return {"source": "yolo", "vision_class": label, "bbox_pdf": bbox,
            "polygon_pdf": rect_polygon(bbox), "bbox_px": bbox, "score": score,
            "yolo_score": score, "mask": None}


def text(value, bbox):
    return {"text": value, "bbox": bbox}


def classify(parts, texts=(), lines=()):
    bundle = {"dpi": 72, "texts": list(texts), "lines": list(lines)}
    prepare_classification_context(bundle)
    assemblies, _ = assemble_canopy_parts(parts, bundle)
    return [_classified_detection(candidate, bundle) for candidate in assemblies]


def test_post_system_uses_siblings_and_bound_text():
    results = classify([
        part("canopy-deck", [100, 200, 300, 215]),
        part("post", [120, 215, 130, 300]),
        part("post", [270, 215, 280, 300]),
        part("base_plate", [115, 296, 135, 305]),
        part("base_plate", [265, 296, 285, 305]),
        part("grid_bubble", [115, 340, 135, 360]),
    ], [text("METAL CANOPY", [150, 180, 230, 192])])
    assert len(results) == 1
    item = results[0]
    assert item["system_type"] == "post_supported"
    diagnostics = item["diagnostics"]
    assert diagnostics["assembly_role_counts"] == {"deck": 1, "post": 2, "base_plate": 2}
    assert diagnostics["posts_detected"] == 2
    assert diagnostics["text_anchors"][0]["binding_method"] == "gated_nearest"
    assert "post_overhead_frame_composition" in diagnostics["anchor_evidence"]
    assert diagnostics["support_bbox_pdf"] == [100, 200, 300, 215]


def test_background_lines_cannot_override_detected_posts_or_create_mixed_support():
    lines = [{"x1": x, "x2": x, "y1": 120, "y2": 200, "width": 1} for x in range(110, 290, 10)]
    item = classify([part("canopy-deck", [100, 200, 300, 215]),
                     part("post", [120, 215, 130, 300], score=0.105)], lines=lines)[0]
    assert item["system_type"] == "post_supported"
    assert item["diagnostics"]["support_inference_label"] == "post"
    assert item["diagnostics"]["hanger_rods_detected"] == 0
    assert item["diagnostics"]["unverified_vector_support_counts"]["rod"] > 2
    assert item["diagnostics"]["support_evidence_low_confidence"]
    assert item["needs_review"]


def test_background_lines_cannot_create_posts_on_detected_rod_canopy():
    item = classify([part("canopy-deck", [100, 200, 300, 215]), part("hangar-rod", [120, 140, 124, 200])],
                    lines=[{"x1": 240, "x2": 240, "y1": 215, "y2": 300}])[0]
    assert item["system_type"] == "rod_hung"
    assert item["diagnostics"]["posts_detected"] == 0


def test_detected_mixed_support_has_no_hanger_rod_tie_break():
    item = classify([part("canopy-deck", [100, 200, 300, 215]), part("post", [120, 215, 130, 300]),
                     part("hangar-rod", [270, 140, 274, 200])])[0]
    assert item["system_type"] == "mixed_support"
    assert item["diagnostics"]["support_inference_label"] == "mixed"
    assert item["needs_review"]


def test_deck_only_model_assembly_does_not_use_lines_to_certify_support():
    item = classify([part("canopy-deck", [100, 200, 300, 215])],
                    lines=[{"x1": 120, "x2": 120, "y1": 100, "y2": 200}])[0]
    assert item["system_type"] == "wall_borne_ambiguous"
    assert item["needs_review"]


def test_mixed_support_does_not_erase_pergola_identity():
    item = classify([part("slat_array", [100, 200, 300, 215]), part("post", [120, 215, 130, 300]),
                     part("hangar-rod", [270, 140, 274, 200])], [text("PERGOLA", [150, 180, 200, 192])])[0]
    assert item["system_type"] == "pergola"
    assert item["diagnostics"]["support_type"] == "mixed_support"


def test_remote_base_plate_cannot_confirm_post_at_same_height():
    item = classify([part("canopy-deck", [100, 200, 300, 215]), part("post", [120, 215, 130, 300]),
                     part("base_plate", [900, 296, 920, 305])])[0]
    assert "base_plate" not in item["diagnostics"]["assembly_role_counts"]


@pytest.mark.parametrize("term,system_type", [("PERGOLA", "pergola"), ("TRELLIS", "trellis"), ("SUNSHADE", "sunshade")])
def test_open_frame_system_needs_no_deck(term, system_type):
    results = classify([part("slat_array", [100, 200, 300, 240]), part("post", [120, 240, 130, 320])],
                       [text(term, [130, 180, 190, 192])])
    assert len(results) == 1
    assert results[0]["system_type"] == system_type
    assert "deck" not in results[0]["diagnostics"]["assembly_role_counts"]


def test_support_only_scene_has_no_canopies_or_review_entries():
    results = classify([part("post", [100, 100, 110, 200]),
                        part("base_plate", [95, 195, 115, 205]),
                        part("grade_line", [50, 200, 250, 202]),
                        part("bolt-connection", [100, 100, 108, 108]),
                        part("grid_bubble", [100, 220, 115, 235]),
                        part("callout_bubble", [120, 220, 135, 235])],
                       [text("CANOPY", [100, 75, 150, 90])])
    assert results == []


def test_isolated_rod_is_not_a_system():
    assert classify([part("hangar-rod", [100, 100, 105, 200])]) == []


def test_text_alone_cannot_create_a_canopy():
    assert classify([], [text("CANOPY", [100, 100, 150, 110])]) == []


def test_sheet_keynote_resolves_tag_but_distant_legend_is_not_direct_anchor():
    results = classify([part("canopy-deck", [100, 200, 300, 215]), part("keynote_tag", [135, 170, 155, 190])],
                       [text("7", [140, 175, 148, 185]),
                        text("7 METAL CANOPY", [400, 400, 500, 415])])
    anchors = results[0]["diagnostics"]["text_anchors"]
    assert len(anchors) == 1
    assert anchors[0]["kind"] == "resolved_keynote_tag"
    assert anchors[0]["resolution_source"] == "sheet_table"
    assert anchors[0]["resolved_text"] == "7 METAL CANOPY"


@pytest.mark.parametrize("definitions", [[], ["7 DOOR TYPE"], ["7 CANOPY", "7 WINDOW TYPE"]])
def test_unresolved_or_conflicting_generic_tag_is_not_anchor(definitions):
    results = classify([part("canopy-deck", [100, 200, 300, 215]), part("keynote_tag", [135, 170, 155, 190])],
                       [text("7", [140, 175, 148, 185]), *[text(value, [400, 400 + index * 20, 500, 415 + index * 20]) for index, value in enumerate(definitions)]])
    assert results[0]["diagnostics"]["text_anchors"] == []


def test_canopy_type_prefix_is_weak_and_needs_review():
    results = classify([part("canopy-deck", [100, 200, 300, 215]), part("keynote_tag", [135, 170, 175, 190])],
                       [text("CAN-1", [140, 175, 170, 185])])
    assert results[0]["diagnostics"]["text_anchors"][0]["weak_anchor"]
    assert results[0]["needs_review"]


def test_leader_binds_to_destination_instead_of_closer_graphic():
    bundle = {"texts": [text("CANOPY", [20, 20, 60, 30])], "lines": [
        {"x1": 60, "y1": 30, "x2": 80, "y2": 70, "width": 0.8},
        {"x1": 80, "y1": 70, "x2": 150, "y2": 100, "width": 0.8},
    ]}
    features = [part("canopy-deck", [30, 50, 70, 60]), part("canopy-deck", [140, 100, 240, 110])]
    bindings = bound_canopy_anchors(features, bundle)
    assert set(bindings) == {1}
    assert bindings[1][0]["binding_method"] == "vector_leader"


def test_adjacent_systems_do_not_share_a_rod_or_post():
    rod = part("hangar-rod", [203, 130, 206, 200])
    results = classify([part("canopy-deck", [100, 200, 200, 215]),
                        part("canopy-deck", [210, 200, 310, 215]), rod,
                        part("post", [202, 215, 208, 300])])
    assert len(results) == 2
    parts = [member for item in results for member in item["diagnostics"]["assembly_parts"]]
    assert sum(member["role"] == "rod" for member in parts) == 1
    assert sum(member["role"] == "post" for member in parts) == 1


@pytest.mark.parametrize("veto", ["mechanical", "downspout"])
def test_mechanical_rod_or_downspout_does_not_prove_rod_hung(veto):
    features = [part("canopy-deck", [100, 200, 300, 215]), part("hangar-rod", [140, 130, 145, 200])]
    labels = []
    if veto == "mechanical":
        labels = [text("DUCT HANGER ROD", [120, 105, 210, 120])]
    else:
        features.append(part("downspout", [140, 130, 145, 200]))
    result = classify(features, labels)[0]
    assert result["system_type"] == "wall_borne_ambiguous"
    assert result["diagnostics"]["hanger_rods_detected"] == 0
    assert result["needs_review"]


def test_elevation_support_absence_is_not_cantilever():
    result = classify([part("canopy-deck", [100, 200, 300, 215])],
                      [text("CANOPY ELEVATION", [150, 180, 250, 192])])[0]
    assert result["system_type"] == "wall_borne_ambiguous"
    assert result["needs_review"]
    assert result["diagnostics"]["support_absence_certified"] is False


def test_vector_mechanical_rod_evidence_is_also_suppressed():
    result = classify([part("canopy-deck", [100, 200, 300, 215])],
                      [text("DUCT HANGER ROD", [120, 105, 210, 120])],
                      [{"x1": 140, "y1": 130, "x2": 140, "y2": 200, "width": 0.8}])[0]
    assert result["system_type"] == "wall_borne_ambiguous"
    assert result["diagnostics"]["hanger_rods_detected"] == 0


@pytest.mark.parametrize("view,expected", [("SECTION", "cantilever"), ("ELEVATION", "wall_borne_ambiguous")])
def test_cantilever_type_requires_section_attachment(view, expected):
    result = classify([part("canopy-deck", [100, 200, 300, 215]),
                       part("wall_attachment_section", [90, 190, 115, 225])],
                      [text("CANOPY " + view, [150, 180, 250, 192])])[0]
    assert result["system_type"] == expected


def test_tree_canopy_label_vetoes_local_candidate():
    assert classify([part("canopy-deck", [100, 200, 300, 215])],
                    [text("TREE CANOPY", [150, 180, 230, 192])]) == []


def test_strict_classification_pipeline_writes_system_evidence(monkeypatch, tmp_path):
    import fitz
    from app.config import Settings
    from app.models import JobConfig, JobRecord
    from app.pipeline import runner
    from app.state import FileStateStore, utc_now
    from app.storage import LocalObjectStorage

    settings = Settings(data_dir=tmp_path, yolo_enabled=True, sam3_enabled=False, view_localization_enabled=False)
    storage = LocalObjectStorage(settings.object_root)
    state = FileStateStore(settings.state_path)
    with fitz.open() as pdf:
        page = pdf.new_page(width=400, height=400)
        page.insert_text((140, 185), "PERGOLA", fontsize=10)
        storage.put_bytes("input.pdf", pdf.tobytes(), "application/pdf")
    config = JobConfig(job_id="context", pdf_key="input.pdf", dpi=72, sam_mode="vision_yolo")
    state.put(JobRecord(job_id="context", config=config, created_at=utc_now(), updated_at=utc_now()).model_dump(mode="json"))
    features = [part("slat_array", [100, 200, 300, 240]), part("post", [120, 240, 130, 320])]
    monkeypatch.setattr(runner, "run_yolo_segmentation", lambda *_args, **_kwargs: (features, []))
    output = runner.run_pipeline_job("context", settings, storage, state, model_path_override=tmp_path / "model.pt")
    assert output["features"][0]["properties"]["system_type"] == "pergola"
    assert state.get("context")["metrics"]["classification_version"] == CLASSIFICATION_VERSION
    diagnostics = json.loads(storage.get_bytes("jobs/context/diagnostics.json"))
    assert diagnostics["detections"][0]["diagnostics"]["sibling_features"]
    assert diagnostics["detections"][0]["diagnostics"]["text_anchors"]
