from io import BytesIO
from types import SimpleNamespace
import threading

import fitz
import numpy as np
from PIL import Image
import pytest

from app.config import Settings
from app.models import ModelReference
from app.pipeline import runner, text_preprocess, view_localization, yolo
from app.pipeline.document_context import extract_document_context
from app.pipeline.drawing_views import inference_anchors, routed_drawing_windows
from app.pipeline.pdf_extract import render_and_extract
from app.pipeline.system_context import prepare_classification_context


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    monkeypatch.setenv("CANOPY_VIEW_LOCALIZATION_ENABLED", "true")
    monkeypatch.setattr(text_preprocess.request, "urlopen", lambda *_a, **_kw: pytest.fail("Unexpected network request"))


def mixed_response():
    return {"complete": True, "views": [
        {"family": "plan", "title": "FLOOR PLAN", "bbox": [0, 0, 500, 1000]},
        {"family": "elevation", "title": "NORTH ELEVATION", "bbox": [500, 0, 1000, 1000]}], "caption_checks": [
        {"caption_id": "caption-001", "role": "view", "view_index": 0},
        {"caption_id": "caption-002", "role": "view", "view_index": 1}]}


def mixed_pdf():
    with fitz.open() as pdf:
        page = pdf.new_page(width=800, height=500)
        page.insert_text((20, 470), "FLOOR PLAN")
        page.insert_text((420, 470), "NORTH ELEVATION")
        page.insert_text((60, 200), "CANOPY ABOVE")
        page.insert_text((460, 200), "METAL CANOPY")
        return pdf.tobytes()


def test_notes_can_overlap_a_drawing_without_becoming_a_second_detector_view():
    regions = view_localization.validate_regions({"complete": True, "views": [
        {"family": "plan", "title": "FLOOR PLAN", "bbox": [0, 0, 900, 1000]},
        {"family": "other", "title": "PLAN NOTES", "bbox": [600, 0, 1000, 1000]},
    ]}, 800, 500)
    assert len(regions) == 2
    assert regions[0]["bbox_pdf"] == [0, 0, 720, 500]


def test_invalid_cross_family_overlap_requests_one_corrected_layout(monkeypatch):
    calls = []
    def read(payload, _settings):
        calls.append(dict(payload["context"]))
        if len(calls) == 1:
            return {"complete": True, "views": [
                {"family": "plan", "title": "FLOOR PLAN", "bbox": [0, 0, 800, 1000]},
                {"family": "elevation", "title": "NORTH ELEVATION", "bbox": [300, 0, 1000, 1000]},
            ]}
        return mixed_response()
    monkeypatch.setattr(view_localization, "read_view_regions", read)
    context = extract_document_context(mixed_pdf(), [1], settings=Settings())
    page = context["pages"][0]
    assert len(calls) == 2
    assert "overlapping viewports" in calls[1]["layout_correction"]
    assert page["view_localization"]["complete"] is True
    assert page["view_localization"]["validation_retry"] is True


@pytest.mark.parametrize("bad", [
    {"complete": False, "views": []},
    {"complete": True, "views": [{"family": "unknown", "bbox": [0, 0, 1000, 1000]}]},
    {"complete": True, "views": [{"family": "plan", "bbox": [True, 0, 1000, 1000]}]},
    {"complete": True, "views": [{"family": "plan", "bbox": [0, 0, float("nan"), 1000]}]},
    {"complete": True, "views": [{"family": "plan", "bbox": [0, 0, 1001, 1000]}]},
    {"complete": True, "views": [
        {"family": "plan", "bbox": [0, 0, 600, 1000]},
        {"family": "elevation", "bbox": [400, 0, 1000, 1000]}]},
])
def test_invalid_or_ambiguous_viewports_are_rejected(bad):
    with pytest.raises(ValueError):
        view_localization.validate_regions(bad, 800, 500)


def test_small_cross_family_caption_gutter_is_split_without_shared_pixels():
    regions = view_localization.validate_regions({"complete": True, "views": [
        {"family": "plan", "title": "PLAN", "bbox": [0, 0, 510, 1000]},
        {"family": "elevation", "title": "ELEVATION", "bbox": [490, 0, 1000, 1000]},
    ]}, 800, 500)
    plan, elevation = regions
    assert plan["bbox_pdf"][2] == elevation["bbox_pdf"][0]
    assert (fitz.Rect(plan["bbox_pdf"]) & fitz.Rect(elevation["bbox_pdf"])).is_empty


def test_native_mixed_page_is_split_once_and_reused_across_family_jobs(monkeypatch):
    calls = []
    def read(payload, settings):
        calls.append(payload)
        assert settings.view_localization_model == "gpt-6-luna"
        return mixed_response()
    monkeypatch.setattr(view_localization, "read_view_regions", read)
    pdf = mixed_pdf()
    context = extract_document_context(pdf, [1], settings=Settings())
    assert len(calls) == 1
    assert set(context["pages"][0]["view_routing"]["detector_families"]) == {"plan", "elevation"}
    for _family in ["plan", "elevation"]:
        bundle, _ = render_and_extract(pdf, 1, 72, settings=Settings(), document_context=context)
        assert bundle["view_regions"] == context["pages"][0]["view_regions"]
        assert len(bundle["inference_anchors"]) == 2
    assert len(calls) == 1


def test_caption_accounting_omission_discards_crops_and_routes_both_models(monkeypatch, tmp_path):
    monkeypatch.setattr(view_localization, "read_view_regions", lambda *_: {
        "complete": True, "views": [{"family": "plan", "bbox": [0, 0, 1000, 1000]}]})
    bundle, png = render_and_extract(mixed_pdf(), 1, 72, settings=Settings())
    assert bundle["view_localization"]["status"] == "full_page_fallback"
    assert "omitted" in bundle["view_localization"]["error"]
    assert bundle["view_localization"]["requires_review"]
    assert "view_regions" not in bundle
    assert view_localization.routed_family(bundle, "auto")["detector_families"] == ["elevation", "plan"]
    for family in ["elevation", "plan"]:
        views = routed_drawing_windows(800, 500, {**bundle, "view_family": family})
        assert any(window.x0 == 0 and window.y0 == 0 and window.x1 == 800 and window.y1 == 500
                   for window, _, _ in views)


@pytest.mark.parametrize("family", ["plan", "elevation"])
def test_tiles_stay_in_their_viewport_and_cover_unlabelled_areas(family):
    bundle = {"page_width": 1600, "page_height": 1000, "view_family": family,
              "view_regions": view_localization.validate_regions(mixed_response(), 1600, 1000),
              "inference_anchors": [{"bbox_normalized": [.48, .3, .49, .31]},
                                    {"bbox_normalized": [.55, .3, .57, .31]}]}
    views = routed_drawing_windows(6400, 4000, bundle)
    assert views[0][1] == "text_anchor_focus"
    assert any(strategy == "grid_fallback" for _, strategy, _ in views)
    for window, _, region in views:
        assert region["family"] == family
        assert 0 <= window.y0 < window.y1 <= 4000
        assert (0 <= window.x0 < window.x1 <= 3200 if family == "plan" else 3200 <= window.x0 < window.x1 <= 6400)
    # Check every pixel interval in the fallback grid, not merely its count.
    # Deduplicated grid windows may already exist as an anchor-context window.
    grids = [w for w, s, _ in views if s != "full_context"]
    for y in range(0, 4000, 100):
        for x in range(0 if family == "plan" else 3200, 3200 if family == "plan" else 6400, 100):
            assert any(w.x0 <= x < w.x1 and w.y0 <= y < w.y1 for w in grids)


def test_offset_viewport_detections_map_back_to_original_pdf(monkeypatch, tmp_path):
    path = tmp_path / "elevation.pt"
    path.touch()
    monkeypatch.setattr(yolo, "_load_yolo_model", lambda *_: object())
    def predict(_model, crops, _settings, **_kwargs):
        assert all(img.size == (400, 500) for img in crops)
        return [SimpleNamespace(names={0: "canopy-deck"}, masks=None,
            boxes=[SimpleNamespace(conf=np.array([.9]), cls=np.array([0]), xyxy=np.array([[10, 20, 100, 80]]))]) for _ in crops]
    monkeypatch.setattr(yolo, "_predict", predict)
    bundle = {"dpi": 72, "page_width": 800, "page_height": 500, "view_family": "elevation",
              "view_regions": view_localization.validate_regions(mixed_response(), 800, 500)}
    parts, _ = yolo.run_yolo_segmentation(Image.new("RGB", (800, 500)), bundle,
        Settings(yolo_enabled=True, yolo_model_path=path))
    assert parts[0]["bbox_pdf"] == [410, 20, 500, 80]
    assert parts[0]["view_family"] == "elevation"


def test_both_models_receive_only_their_family_regions(monkeypatch, tmp_path):
    elevation, plan = tmp_path / "elevation.pt", tmp_path / "plan.pt"
    elevation.touch()
    plan.touch()
    reference = ModelReference(bucket="test", key="elevation", uri="test", etag="test", size=1, family="elevation_v2")
    seen = []
    def infer(image, bundle, settings, model_path):
        seen.append((bundle["view_family"], model_path, routed_drawing_windows(*image.size, bundle)))
        return [], []
    monkeypatch.setattr(runner, "run_yolo_segmentation", infer)
    bundle = {"page_width": 800, "page_height": 500, "view_regions": view_localization.validate_regions(mixed_response(), 800, 500)}
    _, _, metrics = runner.run_routed_yolo_parts(Image.new("RGB", (800, 500)), bundle,
        Settings(yolo_enabled=True, yolo_model_path=elevation, yolo_plan_model_path=plan), reference, elevation)
    assert {family: path for family, path, _ in seen} == {"plan": plan, "elevation": elevation}
    assert all(region["family"] == family for family, _, windows in seen for _, _, region in windows)
    assert len(metrics["detector_models"]) == 2


def test_partial_raster_page_recovers_text_even_with_native_title(monkeypatch):
    buffer = BytesIO()
    Image.new("RGB", (500, 500), "white").save(buffer, format="PNG")
    with fitz.open() as pdf:
        page = pdf.new_page(width=500, height=600)
        page.insert_image(fitz.Rect(0, 0, 500, 500), stream=buffer.getvalue())
        page.insert_text((20, 570), "FLOOR PLAN")
        payload = pdf.tobytes()
    monkeypatch.setattr(text_preprocess, "read_luna_tiles", lambda tiles, _settings: {
        "lines": [{"tile_id": tiles[0]["id"], "text": "CANOPY ABOVE", "bbox": [100, 100, 200, 120]}]})
    monkeypatch.setattr(view_localization, "read_view_regions", lambda *_: {
        "complete": True, "views": [{"family": "plan", "bbox": [0, 0, 1000, 1000]}],
        "caption_checks": [{"caption_id": "caption-001", "role": "view", "view_index": 0}]})
    bundle, _ = render_and_extract(payload, 1, 72, settings=Settings())
    assert bundle["text_preprocessing"]["native_text_readable"]
    assert bundle["text_preprocessing"]["status"] == "recovered"
    assert bundle["inference_anchors"][0]["source"] == "luna_vision"


def test_shared_keynote_uses_local_glyph_coordinates_for_tiles():
    with fitz.open() as pdf:
        page = pdf.new_page(width=500, height=400)
        bundle = {"page_number": 2, "texts": [{"text": "7", "bbox": [200, 100, 210, 110], "source": "pdf_text"}],
                  "document_context": {"pages": [{"page_number": 1, "sheet_code": "A001", "labels": [
                      {"text": "7 METAL CANOPY", "bbox": [10, 20, 100, 30]}]}]}}
        prepare_classification_context(bundle)
        anchors = inference_anchors(page, bundle)
    assert anchors[0]["term"] == "RESOLVED_KEYNOTE"
    assert anchors[0]["bbox_normalized"] == [.4, .25, .42, .275]


def test_spatial_context_cannot_cross_view_boundaries():
    bundle = {"view_family": "elevation", "page_number": 1,
              "view_regions": view_localization.validate_regions(mixed_response(), 800, 500),
              "texts": [{"text": "METAL CANOPY", "bbox": [20, 100, 150, 110]},
                        {"text": "EXHAUST HOOD", "bbox": [420, 100, 550, 110]}]}
    prepare_classification_context(bundle)
    context = runner._region_bundle(bundle, "elevation", "view-002")
    assert not context["classification_context"]["anchors"]
    assert context["classification_context"]["vetoes"]


def test_cached_native_anchors_survive_remote_rasterization(monkeypatch):
    monkeypatch.setattr(view_localization, "read_view_regions", lambda *_: mixed_response())
    source = mixed_pdf()
    context = extract_document_context(source, [1], settings=Settings())
    with fitz.open(stream=source, filetype="pdf") as pdf:
        png = pdf[0].get_pixmap().tobytes("png")
    with fitz.open() as raster:
        page = raster.new_page(width=800, height=500)
        page.insert_image(page.rect, stream=png)
        payload = raster.tobytes()
    monkeypatch.setattr(text_preprocess, "read_luna_tiles", lambda *_: pytest.fail("Cached native text must be preserved"))
    bundle, _ = render_and_extract(payload, 1, 72, settings=Settings(), document_context=context)
    assert len(bundle["inference_anchors"]) == 2
    assert all(row["source"] == "pdf_text" for row in bundle["inference_anchors"])


def test_explicit_family_cannot_run_on_the_other_view_type():
    bundle = {"view_regions": [{"id": "one", "family": "plan", "bbox_pdf": [0, 0, 800, 500]}]}
    assert view_localization.routed_family(bundle, "elevation")["detector_families"] == []


def test_reference_candidate_does_not_force_a_nonexistent_drawing_family(monkeypatch):
    # A plausible title can be a wrapped note. Vision must explicitly account for it.
    def read(payload, _settings):
        assert [c["family_hint"] for c in payload["context"]["caption_candidates"]] == ["elevation", "plan"]
        return {"complete": True, "views": [{"family": "plan", "bbox": [0, 0, 1000, 1000]}],
                "caption_checks": [{"caption_id": "caption-001", "role": "reference", "view_index": None},
                                   {"caption_id": "caption-002", "role": "view", "view_index": 0}]}
    monkeypatch.setattr(view_localization, "read_view_regions", read)
    with fitz.open() as pdf:
        page = pdf.new_page(width=800, height=500)
        page.insert_text((20, 80), "PROPOSED ELEVATIONS")
        page.insert_text((20, 470), "FOUNDATION PLAN")
        context = extract_document_context(pdf.tobytes(), [1], settings=Settings())
    result = context["pages"][0]
    assert result["view_localization"]["complete"]
    assert result["view_routing"]["detector_families"] == ["plan"]


@pytest.mark.parametrize("checks,error", [
    ([], "omitted"),
    ([{"caption_id": "caption-001", "role": "view", "view_index": 1}], "outside"),
    ([{"caption_id": "caption-001", "role": "view", "view_index": True}], "omitted"),
    ([{"caption_id": "caption-001", "role": "uncertain", "view_index": None}], "Unresolved"),
    ([{"caption_id": "caption-001", "role": "reference", "view_index": 0}], "Non-view"),
    ([{"caption_id": "caption-001", "role": "reference", "view_index": None}] * 2, "duplicate"),
])
def test_caption_validation_rejects_missing_or_spatially_wrong_accounting(checks, error):
    candidates = [{"caption_id": "caption-001", "bbox": [20, 800, 200, 900], "family_hint": "elevation"}]
    regions = view_localization.validate_regions(mixed_response(), 800, 500)
    with pytest.raises(ValueError, match=error):
        view_localization.validate_caption_checks({"caption_checks": checks}, candidates, regions, 800, 500)


def test_top_view_detail_uses_geometry_instead_of_caption_family_hint():
    candidates = [{"caption_id": "caption-001", "bbox": [20, 800, 200, 900], "family_hint": "elevation"}]
    output = {"caption_checks": [{"caption_id": "caption-001", "role": "view", "view_index": 0}]}
    view_localization.validate_caption_checks(output, candidates,
        view_localization.validate_regions(mixed_response(), 800, 500), 800, 500)


def test_nearby_caption_expands_crop_to_include_foundation_plan_bottom_edge():
    output = {"complete": True, "views": [{"family": "plan", "bbox": [175, 18, 871, 720]}],
              "caption_checks": [{"caption_id": "caption-001", "role": "view", "view_index": 0}]}
    candidates = [{"caption_id": "caption-001", "bbox": [179, 752, 228, 760]}]
    regions = view_localization.validate_regions(output, 3024, 2160)
    view_localization.validate_caption_checks(output, candidates, regions, 3024, 2160)
    assert regions[0]["bbox_pdf"][3] == pytest.approx(1641.6)
    assert regions[0]["caption_bounds_adjusted"]


def test_caption_expansion_cannot_cross_a_different_drawing_family():
    output = mixed_response()
    output["caption_checks"] = [{"caption_id": "caption-001", "role": "view", "view_index": 0}]
    regions = view_localization.validate_regions(output, 800, 500)
    with pytest.raises(ValueError, match="crosses another"):
        view_localization.validate_caption_checks(output,
            [{"caption_id": "caption-001", "bbox": [495, 800, 510, 900]}], regions, 800, 500)


def test_body_caption_cannot_be_dismissed_as_a_perimeter_title_block():
    with pytest.raises(ValueError, match="inside the drawing area"):
        view_localization.validate_caption_checks(
            {"caption_checks": [{"caption_id": "caption-001", "role": "title_block", "view_index": None}]},
            [{"caption_id": "caption-001", "bbox": [179, 752, 228, 760]}], [], 3024, 2160)


def test_vertical_sheet_filename_at_left_margin_is_title_block_text():
    view_localization.validate_caption_checks(
        {"caption_checks": [{"caption_id": "caption-001", "role": "title_block", "view_index": None}]},
        [{"caption_id": "caption-001", "bbox": [52, 812, 56, 965]}], [], 3024, 2160)


def test_logical_schematics_complete_as_context_without_a_detector_family():
    output = {"complete": True, "views": [{"family": "other", "title": "CANOPY POWER WIRING SCHEMATIC",
                                          "bbox": [100, 500, 450, 950]}], "caption_checks": []}
    regions = view_localization.validate_regions(output, 3024, 2160)
    view_localization.validate_caption_checks(output, [], regions, 3024, 2160)
    assert view_localization.routed_family({"view_regions": regions}, "auto")["detector_families"] == []


def test_rotated_page_context_uses_one_normalized_coordinate_frame():
    with fitz.open() as pdf:
        page = pdf.new_page(width=500, height=800)
        page.set_rotation(90)
        bundle = {"page_number": 1, "page_width": 800, "page_height": 500,
                  "texts": [{"text": "FOUNDATION PLAN", "bbox": [400, 250, 560, 275]}]}
        payload = view_localization.prepare_view_localization(page, bundle, Settings())
    context = payload["context"]
    assert context["labels"][0]["bbox"] == [500, 500, 700, 550]
    assert context["caption_candidates"][0]["bbox"] == [500, 500, 700, 550]
    assert "detector_family_evidence" not in context["native_route"]


def test_single_caption_still_checks_for_untitled_insets(monkeypatch):
    calls = []
    def read(payload, _settings):
        calls.append(payload)
        response = mixed_response()
        response["caption_checks"] = [{"caption_id": "caption-001", "role": "view", "view_index": 1}]
        return response
    monkeypatch.setattr(view_localization, "read_view_regions", read)
    with fitz.open() as pdf:
        page = pdf.new_page(width=800, height=500)
        page.insert_text((420, 470), "NORTH ELEVATION")
        context = extract_document_context(pdf.tobytes(), [1], settings=Settings())
    assert len(calls) == 1
    assert set(context["pages"][0]["view_routing"]["detector_families"]) == {"plan", "elevation"}


def test_old_localization_cache_is_recomputed(monkeypatch):
    monkeypatch.setattr(view_localization, "read_view_regions", lambda *_: mixed_response())
    source = mixed_pdf()
    context = extract_document_context(source, [1], settings=Settings())
    context["pages"][0]["view_localization"]["version"] = "localized-drawing-views-v1"
    calls = []
    def read(*_):
        calls.append(True)
        return mixed_response()
    monkeypatch.setattr(view_localization, "read_view_regions", read)
    bundle, _ = render_and_extract(source, 1, 72, settings=Settings(), document_context=context)
    assert calls == [True]
    assert bundle["view_localization"]["version"] == view_localization.VERSION


def test_document_localization_is_bounded_and_preserves_order_after_page_failure(monkeypatch):
    owner = threading.get_ident()
    render = fitz.Page.get_pixmap
    def serial_render(page, *args, **kwargs):
        assert threading.get_ident() == owner, "PyMuPDF rendering must stay on the owner thread"
        return render(page, *args, **kwargs)
    monkeypatch.setattr(fitz.Page, "get_pixmap", serial_render)
    barrier = threading.Barrier(2)
    active, peak = 0, 0
    lock = threading.Lock()
    def read(payload, _settings):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            barrier.wait(timeout=5)
            if payload["context"]["page_number"] == 2:
                raise TimeoutError("fixture page failure")
            return mixed_response()
        finally:
            with lock:
                active -= 1
    monkeypatch.setattr(view_localization, "read_view_regions", read)
    with fitz.open(stream=mixed_pdf(), filetype="pdf") as source, fitz.open() as document:
        for _ in range(4):
            document.insert_pdf(source)
        context = extract_document_context(document.tobytes(), [1, 2, 3, 4],
                                           settings=Settings(view_localization_concurrency=2))
    assert peak == 2
    assert [p["page_number"] for p in context["pages"]] == [1, 2, 3, 4]
    assert [p["view_localization"]["status"] for p in context["pages"]] == ["localized", "full_page_fallback", "localized", "localized"]


def test_missing_localized_family_model_fails_before_other_detector(monkeypatch, tmp_path):
    elevation = tmp_path / "elevation.pt"
    elevation.touch()
    bundle = {"view_regions": [{"id": "one", "family": "plan", "bbox_pdf": [0, 0, 800, 500]}]}
    monkeypatch.setattr(runner, "run_yolo_segmentation", lambda *_a, **_kw: pytest.fail("Wrong detector"))
    with pytest.raises(RuntimeError, match="No plan_v1 checkpoint"):
        runner.run_routed_yolo_parts(Image.new("RGB", (800, 500)), bundle,
            Settings(yolo_enabled=True, yolo_model_path=elevation, yolo_plan_model_path=None))
