import copy

import fitz
import pytest
from shapely.geometry import Polygon

from app.config import Settings
from app.pipeline.coordinates import rect_polygon
from app.pipeline.document_context import enrich_page_features
from app.pipeline.drawing_evidence import measurement_box
from app.pipeline.geojson import detections_to_geojson
from app.pipeline.pdf_extract import render_and_extract
from app.pipeline.runner import _classified_detection, assemble_routed_parts
from app.pipeline.vector_callouts import bind_vector_callouts
from app.pipeline.vector_geometry import refine_vector_candidates


@pytest.fixture
def extract(monkeypatch):
    monkeypatch.setenv("CANOPY_VIEW_LOCALIZATION_ENABLED", "false")
    monkeypatch.setenv("CANOPY_TEXT_FALLBACK_ENABLED", "false")
    def run(document):
        return render_and_extract(document.tobytes(), 1, 144, settings=Settings())[0]
    return run


def prediction(bounds, family="plan", label="projection_outline"):
    return {"id": "seed", "source": "yolo", "vision_class": label, "view_family": family,
            "bbox_pdf": bounds, "bbox_px": [v*2 for v in bounds], "polygon_pdf": rect_polygon(bounds),
            "score": .82, "yolo_score": .82, "sam_score": 0, "mask": None}


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_closed_concave_subpath_and_short_edges_survive_extraction(extract, rotation):
    with fitz.open() as document:
        page = document.new_page(width=600, height=400)
        points = [(100, 100), (300, 100), (300, 103), (200, 103), (200, 140), (100, 140)]
        shape = page.new_shape()
        shape.draw_polyline(points)
        shape.finish(closePath=True, width=.3)
        shape.commit()
        page.set_rotation(rotation)
        expected = Polygon([tuple(fitz.Point(p)*page.rotation_matrix) for p in points])
        bundle = extract(document)
    actual = Polygon(bundle["closed_paths"][0]["points"])
    assert actual.equals(expected)
    assert any(line["length"] == 3 for line in bundle["shape_lines"])
    assert all(line["length"] >= 5 for line in bundle["lines"])
    assert actual.boundary.length == pytest.approx(sum(l["length"] for l in bundle["shape_lines"]))


@pytest.mark.parametrize("family,label,full,partial", [
    ("plan", "projection_outline", [100, 100, 300, 160], [130, 101, 265, 159]),
    ("elevation", "front-canopy-deck", [100, 100, 300, 103], [140, 99, 270, 104]),
])
def test_partial_prediction_completes_shape_before_classification_and_measurement(extract, family, label, full, partial):
    with fitz.open() as document:
        page = document.new_page(width=600, height=400)
        page.draw_rect(full, width=.3)
        bundle = extract(document)
    bundle["view_family"] = family
    parts = [prediction(partial, family, label)]
    if family == "elevation":
        parts += [prediction([150, 65, 153, 101], family, "front-hanger-rod")]
    original = copy.deepcopy(parts)
    assemblies, _ = assemble_routed_parts(parts, bundle)
    assert len(assemblies) == 1
    assert assemblies[0]["bbox_pdf"] == full
    assert assemblies[0]["bbox_px"] == [v*2 for v in full]
    assert parts == original
    result = _classified_detection(assemblies[0], bundle)
    feature = detections_to_geojson([result])["features"][0]
    assert measurement_box(feature) == full
    assert feature["properties"]["diagnostics"]["vector_refinement"]["status"] == "matched"
    assert Polygon(feature["geometry"]["coordinates"][0]).equals(Polygon(rect_polygon(full)))
    if family == "plan":
        assert result["class"] == "projection_candidate"  # Geometry alone cannot supply identity.


def test_closed_concave_subpath_keeps_its_outline_but_loose_edges_invent_nothing(extract):
    points = [(100, 100), (300, 100), (300, 130), (180, 130), (180, 180), (100, 180)]
    with fitz.open() as document:
        page = document.new_page(width=600, height=400)
        shape = page.new_shape()
        shape.draw_polyline(points)
        shape.finish(closePath=True, width=.3)
        shape.commit()
        bundle = extract(document)
    item = prediction([98, 98, 303, 181])
    result = refine_vector_candidates([item], bundle)[0]
    assert result["vector_refinement"]["method"] == "closed_path"
    assert Polygon(result["polygon_pdf"]).equals(Polygon(points))
    assert Polygon(result["polygon_pdf"]).area < Polygon(rect_polygon(result["bbox_pdf"])).area
    # The same outline from separate strokes is not a single drawn shape. Faces
    # assembled from loose edges were wrong more often than right on held-out pages.
    with fitz.open() as document:
        page = document.new_page(width=600, height=400)
        for a, b in zip(points, points[1:]+points[:1]):
            page.draw_line(a, b, width=.3)
        bundle = extract(document)
    result = refine_vector_candidates([item], bundle)[0]
    assert result["polygon_pdf"] == item["polygon_pdf"]
    assert result["vector_refinement"]["status"] == "unchanged"


@pytest.mark.parametrize("rotation", [0, 90])
def test_unstroked_filled_canopy_bar_completes_a_partial_prediction(extract, rotation):
    with fitz.open() as document:
        page = document.new_page(width=600, height=400)
        page.draw_rect([100, 200, 300, 212], color=None, fill=(.2, .2, .2))
        page.draw_line((0, 260), (600, 260), width=.3)  # unrelated linework
        page.set_rotation(rotation)
        bar = list(fitz.Rect(100, 200, 300, 212) * page.rotation_matrix)
        seed = list(fitz.Rect(150, 199, 260, 213) * page.rotation_matrix)
        bundle = extract(document)
    assert not any(abs(line["y1"] - line["y2"]) < .3 and line["length"] > 150 and 199 < line["y1"] < 213
                   for line in bundle["shape_lines"] if rotation == 0)
    result = refine_vector_candidates([prediction(seed, "elevation", "canopy-deck")], bundle)[0]
    assert result["vector_refinement"]["status"] == "matched"
    assert result["bbox_pdf"] == pytest.approx(bar)


def test_line_cap_keeps_canopy_outline_drawn_after_dense_hatching(extract, monkeypatch):
    from app.pipeline import pdf_extract

    monkeypatch.setattr(pdf_extract, "MAX_VECTOR_LINES", 60)
    with fitz.open() as document:
        page = document.new_page(width=600, height=400)
        for i in range(200):                                    # hatch drawn first
            page.draw_line((20 + i, 300), (20 + i, 301.5), width=.25)
        page.draw_rect([100, 200, 300, 206], width=.25)         # canopy drawn last
        bundle = extract(document)
    assert bundle["vector_shape_line_limit_applied"]
    assert len(bundle["shape_lines"]) == 60
    result = refine_vector_candidates([prediction([110, 199, 290, 207], "elevation", "canopy-deck")], bundle)[0]
    assert result["bbox_pdf"] == pytest.approx([100, 200, 300, 206])


def test_brick_coursing_does_not_carry_an_end_into_the_next_bay(extract):
    with fitz.open() as document:
        page = document.new_page(width=600, height=400)
        page.draw_rect([100, 200, 260, 206], width=.25)        # canopy
        for y in [199 + i * .4 for i in range(25)]:             # brick coursing on the pier
            page.draw_line((40, y), (98.5, y), width=.25)
        page.draw_line((98.5, 190), (98.5, 220), width=.25)    # pier face
        bundle = extract(document)
    result = refine_vector_candidates([prediction([101, 199.5, 259, 206.5], "elevation", "canopy-deck")], bundle)[0]
    assert result["bbox_pdf"] == pytest.approx([100, 200, 260, 206])


def test_ambiguous_closed_subpaths_fall_back_to_the_drawn_bracket():
    from shapely.geometry import box

    from app.pipeline.vector_geometry import VectorBoundaries

    outline, seed = [100, 100, 300, 150], [100, 100, 300, 153.75]
    x0, y0, x1, y1 = outline
    edges = [(x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)]
    # Two closed subpaths fit the seed equally well, so neither may be chosen.
    bundle = {"dpi": 72, "closed_paths": [{"points": rect_polygon(outline)}, {"points": rect_polygon([100, 100, 300, 157.5])}],
              "shape_lines": [dict(x1=a, y1=b, x2=c, y2=d) for a, b, c, d in edges]}
    assert VectorBoundaries(bundle)._closed_path(box(*seed), None) == (None, "ambiguous_boundaries")
    result = refine_vector_candidates([prediction(seed)], bundle)[0]
    assert result["vector_refinement"]["method"] == "bracket"
    assert result["bbox_pdf"] == outline


def test_cap_at_the_detector_end_beats_a_corner_further_along_continuous_lines(extract):
    with fitz.open() as document:
        page = document.new_page(width=700, height=400)
        # A storefront band runs through two canopy bays; each bay's canopy
        # ends at a pier line while the band lines continue to the far corner.
        page.draw_line((50, 200), (650, 200), width=.25)
        page.draw_line((50, 206), (650, 206), width=.25)
        for x in (50, 250, 262, 650):
            page.draw_line((x, 200), (x, 206), width=.25)
        bundle = extract(document)
    result = refine_vector_candidates([prediction([262, 199, 648, 207], "elevation", "canopy-deck")], bundle)[0]
    assert result["bbox_pdf"] == pytest.approx([262, 200, 650, 206])
    # The band lines run on through x=262 (a plain cap); the corner at x=50 is further away.
    assert result["vector_refinement"]["end_evidence"] == ["cap", "corner"]


def test_native_curve_uses_curve_not_control_polygon(extract):
    with fitz.open() as document:
        page = document.new_page(width=600, height=400)
        shape = page.new_shape()
        shape.draw_bezier((100, 100), (100, 50), (300, 50), (300, 100))
        shape.draw_line((300, 100), (100, 100))
        shape.finish(closePath=True)
        shape.commit()
        bundle = extract(document)
    path = max(bundle["closed_paths"], key=lambda p: Polygon(p["points"]).area)
    assert path["bbox"] == pytest.approx([100, 62.5, 300, 100])
    assert all(line["source"] != "vector_curve" for line in bundle["lines"])


def test_ambiguous_adjacent_shapes_do_not_pick_one_or_merge_canopies(extract):
    with fitz.open() as document:
        page = document.new_page(width=600, height=400)
        page.draw_rect([100, 100, 190, 150])
        page.draw_rect([210, 100, 300, 150])
        bundle = extract(document)
    item = prediction([100, 100, 300, 150])
    result = refine_vector_candidates([item], bundle)[0]
    assert result["polygon_pdf"] == item["polygon_pdf"]
    assert result["vector_refinement"]["reason"] == "ambiguous_boundaries"


def test_open_wall_and_out_of_view_shape_leave_prediction_unchanged(extract):
    with fitz.open() as document:
        page = document.new_page(width=600, height=400)
        page.draw_line((100, 100), (300, 100))
        page.draw_line((100, 150), (300, 150))
        bundle = extract(document)
    item = prediction([120, 100, 280, 150])
    assert refine_vector_candidates([item], bundle)[0]["polygon_pdf"] == item["polygon_pdf"]
    bundle["closed_paths"] = [{"points": rect_polygon([100, 100, 300, 150])}]
    bundle["view_regions"] = [{"id": "left", "bbox_pdf": [0, 0, 290, 400]}]
    item["view_region_id"] = "left"
    assert refine_vector_candidates([item], bundle)[0]["polygon_pdf"] == item["polygon_pdf"]
    assert refine_vector_candidates([], bundle) == []
    assert refine_vector_candidates([item], {"lines": [], "closed_paths": []}) == [item]


def feature(bounds):
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [rect_polygon(bounds)]},
            "properties": {"class": "canopy", "bbox_pdf": bounds, "diagnostics": {}}}


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_dogleg_bubble_reference_and_instance_code_bind_before_linking(extract, rotation):
    with fitz.open() as document:
        page = document.new_page(width=650, height=450)
        page.draw_rect([300, 100, 450, 140], width=.3)
        page.draw_circle((100, 230), 12, width=.3)
        page.draw_line((88, 230), (112, 230), width=.3)
        page.insert_text((97, 227), "3", fontsize=7)
        page.insert_text((91, 239), "A310", fontsize=6)
        page.draw_line((112, 230), (220, 230), width=.3)
        page.draw_line((220, 230), (350, 140), width=.3)
        page.insert_text((480, 205), "CN-07", fontsize=8)
        page.draw_line((480, 202), (430, 140), width=.3)
        page.set_rotation(rotation)
        bounds = list(fitz.Rect(300, 100, 450, 140)*page.rotation_matrix)
        bundle = extract(document)
    features = [feature(bounds), feature([10, 10, 30, 30])]
    bind_vector_callouts(features, bundle)
    enrich_page_features({"features": features, "labels": []})
    diagnostics = features[0]["properties"]["diagnostics"]
    assert diagnostics["canopy_identifiers"] == ["CN07"]
    ref = diagnostics["callout_references"][0]
    assert (ref["detail_number"], ref["sheet_code"], ref["method"]) == ("3", "A310", "vector_leader")
    assert diagnostics["canopy_identifier_evidence"][0]["binding_method"] == "vector_leader"
    assert not features[1]["properties"]["diagnostics"]["callout_references"]
    if rotation == 0:
        from app.pipeline.document_composer import compose_document
        plan = features[0]
        plan["id"] = "plan"
        plan["properties"].update(**{"class": "projection_candidate", "system_type": "wall_borne_ambiguous"})
        diagnostics.update(view_family="plan", identity_state="unresolved",
                           review_reasons=["identity_unresolved", "type_undetermined"])
        elevation = feature([100, 100, 250, 105])
        elevation["id"] = "elevation"
        elevation["properties"].update(system_type="rod_hung", needs_review=False)
        elevation["properties"]["diagnostics"].update(view_family="elevation", detail_numbers=["3"])
        composed = compose_document([
            {"page_number": 1, "view_family": "plan", "features": [plan], "sheet_code": "A100"},
            {"page_number": 2, "view_family": "elevation", "features": [elevation], "sheet_code": "A310"},
        ])
        resolved = composed["pages"][0]["features"][0]["properties"]
        assert resolved["class"] == "canopy"
        assert "cross_view_callout" in resolved["diagnostics"]["identity_sources"]


def test_leader_does_not_bind_by_proximity_or_pass_through():
    callout = {"text": "3/A310", "bbox_pdf": [0, 0, 20, 10], "source": "pdf_text",
               "leaders": [{"points": [[20, 5], [200, 5]], "tip": [200, 5]}]}
    features = [feature([40, 0, 90, 10])]
    bind_vector_callouts(features, {"vector_callouts": [callout]})
    assert features[0]["properties"]["diagnostics"] == {}
    # A leader touching two overlapping detections is ambiguous.
    features = [feature([180, 0, 210, 10]), feature([190, 0, 220, 10])]
    bind_vector_callouts(features, {"vector_callouts": [callout]})
    assert all(f["properties"]["diagnostics"] == {} for f in features)


def test_native_keynote_leader_resolves_plan_without_vision_tag(extract):
    with fitz.open() as document:
        page = document.new_page(width=650, height=450)
        page.draw_rect([300, 100, 450, 140], width=.3)
        page.insert_text((100, 203), "12", fontsize=8)
        page.draw_line((111, 200), (220, 200), width=.3)
        page.draw_line((220, 200), (350, 140), width=.3)
        page.insert_text((30, 350), "12 METAL CANOPY", fontsize=8)
        bundle = extract(document)
    bundle["view_family"] = "plan"
    assemblies, _ = assemble_routed_parts([prediction([300, 100, 420, 140])], bundle)
    result = _classified_detection(assemblies[0], bundle)
    assert result["class"] == "canopy"
    assert result["diagnostics"]["text_anchors"][0]["binding_method"] == "vector_leader"


@pytest.mark.parametrize("closed_path", [True, False])
def test_internal_seam_does_not_limit_partial_highlight_to_one_panel(extract, closed_path):
    with fitz.open() as document:
        page = document.new_page(width=600, height=400)
        outline = rect_polygon([100, 100, 300, 160])
        if closed_path:
            page.draw_rect([100, 100, 300, 160], width=.3)
        else:
            for a, b in zip(outline, outline[1:]):
                page.draw_line(a, b, width=.3)
        page.draw_line((200, 100), (200, 160), width=.3)
        bundle = extract(document)
    result = refine_vector_candidates([prediction([100, 100, 210, 160])], bundle)[0]
    assert result["bbox_pdf"] == [100, 100, 300, 160]


def test_code_leader_overrides_nearer_unrelated_canopy():
    callout = {"text": "CN-07", "bbox_pdf": [0, 0, 30, 10], "source": "pdf_text",
               "leaders": [{"points": [[30, 5], [200, 5]], "tip": [200, 5]}]}
    features = [feature([180, 0, 210, 20]), feature([0, 20, 30, 40])]
    bundle = {"vector_callouts": [callout]}
    bind_vector_callouts(features, bundle)
    enrich_page_features({**bundle, "features": features, "labels": [{"text": "CN-07", "bbox": [0, 0, 30, 10]}]})
    assert features[0]["properties"]["diagnostics"]["canopy_identifiers"] == ["CN07"]
    assert features[1]["properties"]["diagnostics"]["canopy_identifiers"] == []


def test_sam_cannot_leave_measurement_and_highlight_using_different_geometry(extract):
    from app.pipeline.sam3 import refine_candidates_with_sam

    with fitz.open() as document:
        page = document.new_page(width=600, height=400)
        page.draw_rect([100, 100, 300, 160], width=.3)
        bundle = extract(document)
    initial = refine_vector_candidates([prediction([110, 100, 250, 160])], bundle)
    sam, _ = refine_candidates_with_sam(initial, [prediction([98, 99, 285, 163])])
    result = refine_vector_candidates(sam, bundle)[0]
    assert result["bbox_pdf"] == result["vector_refinement"]["measurement_bbox_pdf"] == [100, 100, 300, 160]


def test_strict_vision_pipeline_writes_completed_geometry_and_leader_evidence(tmp_path, monkeypatch):
    from app.models import JobConfig, JobRecord
    from app.pipeline import runner
    from app.state import FileStateStore, utc_now
    from app.storage import LocalObjectStorage

    with fitz.open() as document:
        page = document.new_page(width=650, height=450)
        page.draw_rect([300, 100, 450, 140], width=.3)
        page.draw_rect([50, 50, 150, 75], width=.3)  # No model seed: no new detection.
        page.insert_text((300, 80), "CANOPY ABOVE", fontsize=8)
        page.insert_text((100, 203), "3/A310", fontsize=8)
        page.draw_line((129, 200), (220, 200), width=.3)
        page.draw_line((220, 200), (350, 140), width=.3)
        page.insert_text((300, 390), "ROOF PLAN", fontsize=14)
        pdf = document.tobytes()
    settings = Settings(data_dir=tmp_path, storage_backend="local", state_backend="file", queue_backend="local",
                        sam3_enabled=False, yolo_enabled=True, yolo_remote_enabled=False,
                        view_localization_enabled=False, text_fallback_enabled=False)
    storage = LocalObjectStorage(settings.object_root)
    state = FileStateStore(settings.state_path)
    storage.put_bytes("input.pdf", pdf, "application/pdf")
    config = JobConfig(job_id="vectors", pdf_key="input.pdf", dpi=144, sam_mode="vision_yolo", view_family="plan")
    now = utc_now()
    state.put(JobRecord(job_id="vectors", config=config, created_at=now, updated_at=now).model_dump(mode="json"))
    monkeypatch.setattr(runner, "run_routed_yolo_parts", lambda *_args, **_kwargs:
                        ([prediction([300, 100, 420, 140])], [], {}))
    output = runner.run_pipeline_job("vectors", settings, storage, state)
    assert len(output["features"]) == 1
    props = output["features"][0]["properties"]
    assert props["bbox_pdf"] == [300, 100, 450, 140]
    assert props["diagnostics"]["callout_references"][0]["sheet_code"] == "A310"
    assert props["diagnostics"]["callout_references"][0]["method"] == "vector_leader"
    assert storage.get_json("jobs/vectors/result.geojson") == output
    assert storage.exists("jobs/vectors/overlay.png")
