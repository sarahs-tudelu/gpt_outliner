from __future__ import annotations

import json

import pytest

from app.pipeline.coordinates import rect_polygon
from app.pipeline.plan_projections import PLAN_CLASSIFICATION_VERSION, assemble_plan_projections
from app.pipeline.runner import _classified_detection
from app.pipeline.system_context import prepare_classification_context


def part(label, bbox, score=0.82):
    return {"source": "yolo", "vision_class": label, "bbox_pdf": bbox,
            "polygon_pdf": rect_polygon(bbox), "bbox_px": bbox, "score": score,
            "yolo_score": score, "mask": None}


def text(value, bbox):
    return {"text": value, "bbox": bbox}


def classify(parts, texts=(), lines=(), view_family="plan"):
    bundle = {"dpi": 72, "view_family": view_family, "texts": list(texts), "lines": list(lines)}
    prepare_classification_context(bundle)
    candidates, _ = assemble_plan_projections(parts, bundle)
    return [_classified_detection(candidate, bundle) for candidate in candidates]


OUTLINE = [100, 200, 300, 300]


def test_unlabeled_outline_is_a_projection_candidate_not_a_canopy():
    results = classify([
        part("projection_outline", OUTLINE),
        part("column_symbol", [104, 204, 112, 212]),
        part("column_symbol", [288, 204, 296, 212]),
        part("grid_bubble", [95, 330, 110, 345]),
    ])
    assert len(results) == 1
    item = results[0]
    assert item["class"] == "projection_candidate"
    assert item["needs_review"]
    diagnostics = item["diagnostics"]
    assert diagnostics["identity_state"] == "unresolved"
    assert diagnostics["system_type"] == "post_supported"
    assert diagnostics["cross_view_required"]
    assert "identity_unresolved" in diagnostics["review_reasons"]
    assert diagnostics["support_discovery_weight"] == 0
    assert diagnostics["classification_version"] == PLAN_CLASSIFICATION_VERSION


def test_support_only_plan_scene_yields_no_proposal_at_all():
    assert classify([
        part("column_symbol", [104, 204, 112, 212]),
        part("footing_symbol", [100, 200, 116, 216]),
        part("grid_bubble", [95, 330, 110, 345]),
        part("callout_bubble", [320, 200, 350, 230]),
        part("moment_flag", [150, 150, 160, 160]),
    ], [text("CANOPY", [100, 170, 150, 182])]) == []


def test_plan_text_alone_creates_nothing():
    assert classify([], [text("LINE OF CANOPY ABOVE", [120, 180, 260, 192])]) == []


def test_bound_canopy_text_resolves_identity_but_type_still_needs_review():
    item = classify([part("projection_outline", OUTLINE)],
                    [text("LINE OF CANOPY ABOVE", [120, 180, 260, 192])])[0]
    assert item["class"] == "canopy"
    assert item["diagnostics"]["identity_state"] == "text_bound"
    assert item["system_type"] == "wall_borne_ambiguous"
    assert item["needs_review"]
    assert item["diagnostics"]["review_reasons"] == ["type_undetermined"]


def test_bound_text_with_columns_and_footings_is_post_supported_and_clean():
    item = classify([
        part("projection_outline", OUTLINE),
        part("column_symbol", [104, 204, 112, 212]),
        part("column_symbol", [288, 204, 296, 212]),
        part("footing_symbol", [100, 200, 116, 216]),
    ], [text("METAL CANOPY", [150, 180, 230, 192])])[0]
    assert item["class"] == "canopy"
    assert item["system_type"] == "post_supported"
    assert item["diagnostics"]["type_evidence"] == "column_symbol+footing_symbol"
    assert item["diagnostics"]["assembly_role_counts"] == {"outline": 1, "column": 2, "footing": 1}
    assert not item["needs_review"]


@pytest.mark.parametrize("score,needs_review", [(0.052, True), (0.078, True), (0.549, True), (0.55, False)])
def test_bound_identity_and_support_cannot_clear_uncertain_projection_geometry(score, needs_review):
    item = classify([
        part("projection_outline", OUTLINE, score=score),
        part("column_symbol", [104, 204, 112, 212]),
        part("footing_symbol", [100, 200, 116, 216]),
    ], [text("METAL CANOPY", [150, 180, 230, 192])])[0]
    assert item["class"] == "canopy" and item["system_type"] == "post_supported"
    assert item["confidence"] > .75  # Identity/type evidence is separate from footprint confidence.
    assert item["needs_review"] is needs_review
    assert ("projection_geometry_low_confidence" in item["diagnostics"]["review_reasons"]) is needs_review
    assert item["diagnostics"]["geometry_confidence"] == score
    assert item["diagnostics"]["geometry_review_threshold"] == .55


def test_projecting_member_is_the_plan_cantilever_arbiter():
    item = classify([
        part("projection_outline", OUTLINE),
        part("projecting_member", [60, 240, 140, 248]),
    ], [text("CANOPY", [150, 180, 200, 192])])[0]
    assert item["system_type"] == "cantilever"
    assert item["diagnostics"]["cantilever_type_arbiter"] == "plan_evidence"
    assert "plan_cantilever_evidence" in item["diagnostics"]["anchor_evidence"]


def test_overhang_label_vetoes_outline_only_on_plan_pages():
    parts = [part("projection_outline", OUTLINE)]
    labels = [text("ROOF OVERHANG ABOVE", [120, 180, 260, 192])]
    assert classify(parts, labels) == []
    bundle = {"dpi": 72, "view_family": "elevation", "texts": labels, "lines": []}
    prepare_classification_context(bundle)
    assert not bundle["classification_context"]["vetoes"]


def test_canopy_word_keeps_a_deck_above_label_as_an_anchor():
    item = classify([part("projection_outline", OUTLINE)],
                    [text("LINE OF CANOPY DECK ABOVE", [120, 180, 260, 192])])[0]
    assert item["class"] == "canopy"


def test_sheet_keynote_resolves_plan_outline():
    item = classify([part("projection_outline", OUTLINE), part("keynote_tag", [135, 170, 155, 190])],
                    [text("7", [140, 175, 148, 185]), text("7 ENTRANCE CANOPY", [400, 400, 500, 415])])[0]
    assert item["class"] == "canopy"
    assert item["diagnostics"]["identity_state"] == "keynote_resolved"
    assert item["diagnostics"]["identity_sources"] == ["sheet_table"]


def test_type_prefix_tag_is_weak_identity():
    item = classify([part("projection_outline", OUTLINE), part("keynote_tag", [135, 170, 175, 190])],
                    [text("CAN-1", [140, 175, 170, 185])])[0]
    assert item["class"] == "canopy"
    assert item["diagnostics"]["identity_state"] == "weak"
    assert item["needs_review"]
    assert "identity_weak" in item["diagnostics"]["review_reasons"]


def test_callout_reference_next_to_outline_is_recorded_for_cross_view_join():
    item = classify([part("projection_outline", OUTLINE), part("callout_bubble", [310, 200, 340, 230])],
                    [text("3/A5.1", [312, 205, 338, 225])])[0]
    assert item["class"] == "projection_candidate"
    references = item["diagnostics"]["callout_references"]
    assert references[0]["sheet_code"] == "A5.1"
    assert references[0]["detail"] == "3"


@pytest.mark.parametrize("term,system_type", [("PERGOLA", "pergola"), ("TRELLIS", "trellis")])
def test_slat_array_seeds_open_frame_types_without_an_outline(term, system_type):
    item = classify([part("slat_array", [100, 200, 300, 260])], [text(term, [130, 180, 190, 192])])[0]
    assert item["class"] == "canopy"
    assert item["system_type"] == system_type


def test_column_and_projecting_member_conflict_is_flagged():
    item = classify([
        part("projection_outline", OUTLINE),
        part("column_symbol", [104, 204, 112, 212]),
        part("projecting_member", [60, 240, 140, 248]),
    ], [text("CANOPY", [150, 180, 200, 192])])[0]
    assert item["system_type"] == "mixed_support"
    assert "support_conflict" in item["diagnostics"]["review_reasons"]


def _plan_pdf_bytes(label: str) -> bytes:
    import fitz

    with fitz.open() as pdf:
        page = pdf.new_page(width=400, height=400)
        page.insert_text((300, 385), "ROOF PLAN", fontsize=9)
        if label:
            page.insert_text((150, 188), label, fontsize=10)
        return pdf.tobytes()


def _job(tmp_path, settings, pdf_bytes):
    from app.models import JobConfig, JobRecord
    from app.state import FileStateStore, utc_now
    from app.storage import LocalObjectStorage

    storage = LocalObjectStorage(settings.object_root)
    state = FileStateStore(settings.state_path)
    storage.put_bytes("input.pdf", pdf_bytes, "application/pdf")
    config = JobConfig(job_id="plan", pdf_key="input.pdf", dpi=72, sam_mode="vision_yolo")
    state.put(JobRecord(job_id="plan", config=config, created_at=utc_now(), updated_at=utc_now()).model_dump(mode="json"))
    return storage, state


def test_plan_page_without_plan_checkpoint_fails_visibly(tmp_path, monkeypatch):
    from app.config import Settings
    from app.pipeline import runner

    settings = Settings(data_dir=tmp_path, yolo_enabled=True, sam3_enabled=False, yolo_plan_model_path=None)
    storage, state = _job(tmp_path, settings, _plan_pdf_bytes("CANOPY ABOVE"))
    monkeypatch.setattr(runner, "run_yolo_segmentation", lambda *_a, **_k: pytest.fail("elevation weights must not run on a plan page"))
    with pytest.raises(RuntimeError, match="No plan_v1 checkpoint"):
        runner.run_pipeline_job("plan", settings, storage, state)
    record = state.get("plan")
    assert record["status"] == "failed"
    assert any("No plan_v1 checkpoint" in error for error in record["errors"])


def test_plan_pipeline_routes_page_and_writes_projection_evidence(tmp_path, monkeypatch):
    from app.config import Settings
    from app.pipeline import runner

    plan_weights = tmp_path / "plan.pt"
    plan_weights.write_bytes(b"stub")
    settings = Settings(data_dir=tmp_path, yolo_enabled=True, sam3_enabled=False, yolo_plan_model_path=plan_weights)
    storage, state = _job(tmp_path, settings, _plan_pdf_bytes("CANOPY ABOVE"))
    features = [part("projection_outline", OUTLINE), part("column_symbol", [104, 204, 112, 212]),
                part("projection_outline", [320, 320, 390, 390])]
    seen = {}

    def fake_yolo(_image, _bundle, yolo_settings, model_path=None):
        seen["model_path"] = model_path
        seen["class_confidence"] = yolo_settings.yolo_class_confidence
        return features, ["fake plan detector"]

    monkeypatch.setattr(runner, "run_yolo_segmentation", fake_yolo)
    output = runner.run_pipeline_job("plan", settings, storage, state)
    assert seen["model_path"] == plan_weights
    assert "projection_outline" in seen["class_confidence"]
    classes = sorted(feature["properties"]["class"] for feature in output["features"])
    assert classes == ["canopy", "projection_candidate"]
    canopy = next(feature for feature in output["features"] if feature["properties"]["class"] == "canopy")
    assert canopy["properties"]["system_type"] == "post_supported"
    assert canopy["properties"]["diagnostics"]["identity_state"] == "text_bound"
    assert canopy["properties"]["diagnostics"]["view_family"] == "plan"
    record = state.get("plan")
    assert record["metrics"]["classification_version"] == PLAN_CLASSIFICATION_VERSION
    assert record["metrics"]["canopy_count"] == 1
    assert record["metrics"]["projection_candidate_count"] == 1
    diagnostics = json.loads(storage.get_bytes("jobs/plan/diagnostics.json"))
    assert diagnostics["bundle_summary"]["view_routing"]["view_family"] == "plan"
    assert storage.exists("jobs/plan/overlay.png")
