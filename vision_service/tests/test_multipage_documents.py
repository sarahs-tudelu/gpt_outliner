from __future__ import annotations

import asyncio
from io import BytesIO

import fitz
import pytest
from fastapi import HTTPException, UploadFile
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import app
from app.api import routes
from app.pipeline.document_context import extract_document_context, enrich_page_features, shared_definitions, resolve_document_keynotes
from app.pipeline.document_composer import compose_document
from app.pipeline.pdf_extract import render_and_extract
from app.pipeline.system_context import bound_canopy_anchors
from app.services import documents, job_records
from app.state import FileStateStore
from app.storage import LocalObjectStorage


def drawing_set() -> bytes:
    with fitz.open() as pdf:
        for code, caption in [("A101", "1 CAN-1 CANOPY PLAN"), ("A201", "2 CAN-1 CANOPY ELEVATION"), ("A501", "3 CAN-1 CANOPY WALL SECTION")]:
            page = pdf.new_page(width=600, height=400)
            page.draw_rect(fitz.Rect(100, 100, 300, 120))
            page.insert_text((110, 160), caption)
            page.insert_text((500, 380), code)
        pdf[0].insert_text((100, 220), "3/A501")
        pdf[2].insert_text((100, 240), "12 - POST SUPPORTED CANOPY")
        return pdf.tobytes()


def feature(name, klass="canopy", system_type="post_supported", identifier=None, level=None, review=False):
    return {"type": "Feature", "id": name,
            "geometry": {"type": "Polygon", "coordinates": [[[100, 100], [300, 100], [300, 120], [100, 120], [100, 100]]]},
            "properties": {"class": klass, "system_type": system_type, "needs_review": review,
                           "bbox_pdf": [100, 100, 300, 120], "diagnostics": {
                               "canopy_identifiers": [identifier] if identifier else [], "level": level,
                               "review_reasons": ["identity_unresolved", "type_undetermined"] if klass == "projection_candidate" else ["low_confidence"] if review else []}}}


@pytest.fixture
def service(monkeypatch, tmp_path):
    settings = Settings(data_dir=tmp_path, run_inline=False)
    storage = LocalObjectStorage(settings.object_root)
    state = FileStateStore(settings.state_path)
    for module in [routes, documents, job_records]:
        monkeypatch.setattr(module, "storage", lambda: storage)
        monkeypatch.setattr(module, "state", lambda: state)
    monkeypatch.setattr(routes, "settings", lambda: settings)
    monkeypatch.setattr(job_records, "settings", lambda: settings)
    from app import dependencies
    monkeypatch.setattr(dependencies, "settings", lambda: settings)
    sent = []
    monkeypatch.setattr(routes, "_dispatch_job", lambda job_id, tasks: sent.append(job_id))
    return storage, state, sent


def test_pdf_uploaded_once_all_pages_dispatched_with_shared_preprocessed_context(service):
    storage, state, sent = service
    with TestClient(app) as client:
        response = client.post("/documents", files={"file": ("three-views.pdf", drawing_set(), "application/pdf")}, data={"sam_mode": "geometry_only"})
        assert response.status_code == 200, response.text
        document = response.json()
        assert len(document["pages"]) == len(sent) == 3
        records = [state.get(job_id) for job_id in sent]
        assert len({record["config"]["pdf_key"] for record in records}) == 1
        assert all(record["config"]["pdf_key"].startswith("jobs/documents/")
                   and record["config"]["document_context_key"].startswith("jobs/documents/") for record in records)
        context = storage.get_json(records[0]["config"]["document_context_key"])
        assert [page["sheet_code"] for page in context["pages"]] == ["A101", "A201", "A501"]
        assert [page["view_family"] for page in context["pages"]] == ["plan", "elevation", "elevation"]
        assert shared_definitions(context, 1)["12"][0]["source_page_number"] == 3
        assert client.get(f"/documents/{document['document_id']}").status_code == 200
        assert client.get("/documents/../result").status_code == 404


def test_plan_and_elevation_link_and_reference_their_typical_section(service):
    storage, state, sent = service
    result = asyncio.run(documents.create_document(UploadFile(filename="set.pdf", file=BytesIO(drawing_set())), "all", 200, "geometry_only", [], None, "auto"))
    for page in result["pages"]:
        job_id, number = page["job_id"], page["page_number"]
        f = feature("det-001", "projection_candidate" if number == 1 else "canopy", "wall_borne_ambiguous" if number == 1 else "post_supported")
        key = f"jobs/{job_id}/result.geojson"
        storage.put_json(key, {"type": "FeatureCollection", "features": [f]})
        state.update(job_id, lambda record: record.update(status="completed", progress=100, artifacts={"result": key}))
    composed = documents.document_result(result["document_id"])
    assert composed["context_complete"]
    assert composed["system_summary"]["physical_canopy_systems"] == 1
    # The wall section is a typical detail the canopy references, not one of its views.
    assert len(composed["canopy_systems"][0]["views"]) == 2
    assert composed["canopy_systems"][0]["section_details"] == [composed["section_details"][0]["detail_id"]]
    assert composed["pages"][0]["features"][0]["properties"]["class"] == "canopy"
    assert composed["pages"][0]["features"][0]["properties"]["system_type"] == "post_supported"
    assert composed["canopy_systems"][0]["system_type"] == "post_supported"
    # A manual page correction is consumed by the next composition, without
    # replacing source page artifacts or requiring inference again.
    section_key = f"jobs/{result['pages'][2]['job_id']}/result.geojson"
    corrected = storage.get_json(section_key)
    corrected["features"][0]["properties"]["system_type"] = "rod_hung"
    storage.put_json(section_key, corrected)
    assert documents.document_result(result["document_id"])["canopy_systems"][0]["system_type"] == "mixed_support"


def test_shared_face_does_not_override_different_canopy_ids():
    pages = []
    for number, identifier in [(1, "CAN1"), (2, "CAN2")]:
        f = feature("det-001", identifier=identifier)
        f["properties"]["diagnostics"]["face"] = "north"
        pages.append({"page_number": number, "view_family": "elevation", "features": [f]})
    result = compose_document(pages)
    assert result["system_summary"]["physical_canopy_systems"] == 2


def test_transitive_identity_bridge_cannot_merge_conflicting_ids():
    pages = []
    for number, identifiers in [(1, ["CAN1"]), (2, ["CAN1", "CAN2"]), (3, ["CAN2"])]:
        f = feature("det-001")
        f["properties"]["diagnostics"]["canopy_identifiers"] = identifiers
        pages.append({"page_number": number, "view_family": "elevation", "features": [f]})
    result = compose_document(pages)
    assert result["system_summary"]["physical_canopy_systems"] == 2
    assert not any({view["page_number"] for view in system["views"]} == {1, 2, 3}
                   for system in result["canopy_systems"])


def test_partial_context_keeps_completed_page_results_reviewable(service):
    storage, state, _ = service
    doc = asyncio.run(documents.create_document(UploadFile(filename="set.pdf", file=BytesIO(drawing_set())), "2-3", 200, "geometry_only", [], None, "auto"))
    good, failed = [page["job_id"] for page in doc["pages"]]
    key = f"jobs/{good}/result.geojson"
    storage.put_json(key, {"features": [feature("det-001")]})
    state.update(good, lambda record: record.update(status="completed", progress=100, artifacts={"result": key}))
    state.update(failed, lambda record: record.update(status="failed"))
    assert documents.get_document(doc["document_id"])["status"] == "partial"
    result = documents.document_result(doc["document_id"])
    assert not result["context_complete"]
    assert result["pages"][0]["features"][0]["properties"]["needs_review"]


def test_shared_keynote_is_resolved_before_yolo_render_and_retains_source_page():
    context = extract_document_context(drawing_set(), [1, 2, 3])
    with fitz.open() as pdf:
        page = pdf.new_page(width=600, height=400)
        page.insert_text((100, 100), "12")
        payload = pdf.tobytes()
    bundle, _ = render_and_extract(payload, 1, 72, document_context={**context, "current_page_number": 1})
    assert bundle["classification_context"]["definitions"]["12"][0]["source_page_number"] == 3
    tag = bundle["classification_context"]["tag_labels"][0]
    bbox = tag["bbox_pdf"]
    candidates = [{"bbox_pdf": [bbox[0], bbox[3] + 1, bbox[2] + 30, bbox[3] + 12]}]
    anchors = bound_canopy_anchors(candidates, bundle, [{"vision_class": "keynote_tag", "bbox_pdf": bbox}])
    assert anchors[0][0]["definition_source_page"] == 3
    assert anchors[0][0]["resolution_source"] == "drawing_set_table"
    assert anchors[0][0]["definition_bbox_pdf"] is None


@pytest.mark.parametrize("selection", ["0", "3-2", "4", "1,garbage", "1-999999999"])
def test_invalid_page_selection(selection):
    with pytest.raises(HTTPException):
        documents.select_pages(selection, 3)


def test_duplicate_labels_and_generic_sheet_reference_do_not_merge_multiple_canopies():
    a, b = feature("a", identifier="CAN1"), feature("b", identifier="CAN1")
    p = feature("p", "projection_candidate", "wall_borne_ambiguous", identifier="CAN1")
    p["properties"]["diagnostics"]["callout_references"] = [{"sheet_code": "A201"}]
    result = compose_document([{"page_number": 1, "view_family": "plan", "features": [p]},
                               {"page_number": 2, "sheet_code": "A201", "view_family": "elevation", "features": [a, b]}])
    assert result["pages"][0]["features"][0]["properties"]["class"] == "projection_candidate"
    assert len(result["canopy_systems"]) == 2


def test_detail_reference_selects_one_of_two_systems_on_target_sheet():
    a, b = feature("a"), feature("b", system_type="rod_hung")
    a["properties"]["diagnostics"]["detail_numbers"] = ["2"]
    b["properties"]["diagnostics"]["detail_numbers"] = ["3"]
    p = feature("p", "projection_candidate", "wall_borne_ambiguous")
    p["properties"]["diagnostics"]["callout_references"] = [{"sheet_code": "A201", "detail_number": "2"}]
    result = compose_document([{"page_number": 1, "view_family": "plan", "features": [p]},
                               {"page_number": 2, "sheet_code": "A201", "view_family": "elevation", "features": [a, b]}])
    assert result["pages"][0]["features"][0]["properties"]["system_type"] == "post_supported"
    assert len(result["canopy_systems"]) == 2


def test_different_levels_do_not_link_and_source_uncertainty_is_preserved():
    for level, expected in [("2", 2), ("1", 1)]:
        a, b = feature("a", identifier="CAN1", level="1", review=True), feature("b", identifier="CAN1", level=level)
        result = compose_document([{"page_number": 1, "view_family": "elevation", "features": [a]},
                                   {"page_number": 2, "view_family": "elevation", "features": [b]}])
        assert len(result["canopy_systems"]) == expected
        if level == "1":
            assert result["pages"][1]["features"][0]["properties"]["needs_review"]


def test_conflicting_shared_keynotes_are_withheld():
    context = {"pages": [{"page_number": n, "labels": [{"text": text, "bbox": [1, 2, 3, 4]}]}
                         for n, text in [(2, "12 - CANOPY"), (3, "12 - ROOF OVERHANG")]]}
    assert shared_definitions(context, 1) == {}


def test_scanned_legend_recovered_later_can_resolve_a_plan_keynote_without_reinference():
    candidate = feature("plan", "projection_candidate", "wall_borne_ambiguous")
    pages = [{"page_number": 1, "view_family": "plan", "features": [candidate],
              "labels": [{"text": "12", "bbox": [105, 121, 119, 131], "source": "pdf_text"}],
              "keynote_tags": [{"vision_class": "keynote_tag", "bbox_pdf": [105, 121, 119, 131]}]},
             {"page_number": 2, "view_family": "elevation", "features": [],
              "labels": [{"text": "12 - POST SUPPORTED CANOPY", "bbox": [300, 200, 450, 215], "source": "luna_vision"}]}]
    resolve_document_keynotes(pages)
    props = candidate["properties"]
    assert props["class"] == "canopy"
    assert props["needs_review"]
    assert props["diagnostics"]["text_anchors"][0]["definition_source_page"] == 2
    assert props["diagnostics"]["text_anchors"][0]["weak_anchor"]


def test_shared_pdf_context_precedes_vision_render(monkeypatch):
    from app.pipeline import document_context
    events = []
    original_shared, original_pixmap = document_context.shared_definitions, fitz.Page.get_pixmap
    def shared(*args):
        events.append("shared_labels")
        return original_shared(*args)
    def pixmap(*args, **kwargs):
        events.append("render")
        return original_pixmap(*args, **kwargs)
    monkeypatch.setattr(document_context, "shared_definitions", shared)
    monkeypatch.setattr(fitz.Page, "get_pixmap", pixmap)
    render_and_extract(drawing_set(), 1, 72, document_context=extract_document_context(drawing_set(), [1, 2, 3]))
    assert events.index("shared_labels") < events.index("render")


def test_gpu_context_validator_rejects_unbounded_or_invalid_labels():
    from workers.runpod.handler import _document_context
    assert _document_context({"pages": [{"page_number": 1, "labels": []}]})
    for value in [{"pages": []}, {"pages": [{"page_number": 1, "labels": ["invalid"]}]},
                  {"pages": [{"page_number": 1, "labels": [{"text": "CANOPY", "bbox": [0, "bad", 1, 2]}]}]}]:
        with pytest.raises(ValueError):
            _document_context(value)


def test_manual_review_clear_is_preserved_when_no_new_cross_view_conflict_exists():
    item = feature("reviewed", review=True)
    item["properties"]["needs_review"] = False
    item["properties"]["diagnostics"]["needs_review"] = False
    result = compose_document([{"page_number": 1, "view_family": "elevation", "features": [item]}])
    assert not result["pages"][0]["features"][0]["properties"]["needs_review"]


def test_floor_plan_caption_is_not_a_level_and_canopy_tag_is_not_a_sheet_number():
    from app.pipeline.document_context import describe_page
    page = {"page_number": 1, "page_width": 600, "page_height": 400, "texts": [
        {"text": "FLOOR PLAN", "bbox": [110, 140, 250, 160]},
        {"text": "A101", "bbox": [500, 360, 550, 380]},
        {"text": "CAN-1", "bbox": [500, 200, 550, 220]}]}
    described = describe_page(page)
    assert described["sheet_code"] == "A101"
    described["features"] = [feature("plan")]
    enrich_page_features(described)
    assert not described["features"][0]["properties"]["diagnostics"].get("level")


@pytest.mark.parametrize("operation", ["canopy_yolo", "yolo_parts"])
def test_gpu_plan_page_without_checkpoint_fails_without_loading_elevation_yolo(monkeypatch, operation):
    import base64
    from workers.runpod import handler as gpu
    from app.services.runpod_inference import _validated_output
    original_settings = Settings
    monkeypatch.setattr(gpu, "Settings", lambda **kwargs: original_settings(**kwargs, runpod_model_catalog_enabled=False,
        yolo_plan_model_path=None, view_localization_enabled=False, text_fallback_enabled=False))
    monkeypatch.setattr(gpu, "cuda_model_metrics", lambda *args: pytest.fail("Skipped YOLO has no predictor metrics"))
    monkeypatch.setattr(gpu, "run_yolo_segmentation", lambda *args, **kwargs: pytest.fail("Plan must not run elevation YOLO"))
    from app.pipeline import runner
    monkeypatch.setattr(runner, "run_yolo_segmentation", lambda *args, **kwargs: pytest.fail("Plan must not run elevation YOLO"))
    monkeypatch.setattr(gpu, "_cuda_skip_metrics", lambda: {"yolo_execution_skipped": True,
                      "yolo_skip_reason": "plan_checkpoint_unavailable", "gpu_runtime_device": "cuda:0", "gpu_runtime_gpu_name": "test GPU"})
    with fitz.open() as pdf:
        page = pdf.new_page(width=600, height=400)
        page.insert_text((420, 360), "ROOF PLAN")
        encoded = base64.b64encode(pdf.tobytes()).decode()
    reference = {"bucket": "bucket", "key": "elevation.pt", "uri": "s3://bucket/elevation.pt", "etag": "etag", "size": 1, "family": "elevation_v2"}
    with pytest.raises(RuntimeError, match="No plan_v1 checkpoint"):
        gpu.handler({"id": "own-test", "input": {"operation": operation, "pdf_base64": encoded, "model_reference": reference}})


def test_dense_sheet_retains_late_canopy_ids_and_detail_references():
    from app.pipeline.document_context import describe_page
    text = [{"text": str(index), "bbox": [400, index, 410, index + 8]} for index in range(1, 200)]
    text.extend([{"text": "CAN-45 CANOPY SECTION", "bbox": [110, 140, 280, 160]},
                 {"text": "2/A501", "bbox": [110, 121, 180, 135]}])
    page = describe_page({"page_number": 1, "page_width": 600, "page_height": 400, "texts": text})
    assert len(page["labels"]) == 160
    page["features"] = [feature("canopy")]
    enrich_page_features(page)
    diag = page["features"][0]["properties"]["diagnostics"]
    assert diag["canopy_identifiers"] == ["CAN45"]
    assert {"detail_number": "2", "sheet_code": "A501"} in diag["callout_references"]


@pytest.fixture
def selectable_models(service, monkeypatch):
    settings = job_records.settings()
    settings.runpod_model_catalog_enabled = True
    settings.runpod_endpoint_id = "fixture-endpoint"
    monkeypatch.setattr(documents, "extract_document_context", lambda *_a, **_kw: {
        "version": "selection-fixture", "pages": [
            {"page_number": n, "view_family": family, "page_width": 600, "page_height": 400,
             "labels": [], "view_routing": {"detector_families": ["plan", "elevation"]}}
            for n, family in [(1, "elevation"), (2, "plan")]
    ]})
    return service


def test_independent_family_selections_are_pinned_for_every_mixed_page_pass(selectable_models):
    from app.model_catalog import catalog_entry
    _, state, sent = selectable_models
    with TestClient(app) as client:
        response = client.post("/documents", files={"file": ("mixed.pdf", drawing_set(), "application/pdf")},
            data={"pages": "1,2", "dpi": 125, "view_family": "auto", "sam_mode": "vision_yolo",
                  "elevation_model_ref": "original-3-class", "plan_model_ref": "plan-r16-epoch6"})
    assert response.status_code == 200, response.text
    assert len(sent) == 4
    for job_id in sent:
        config = state.get(job_id)["config"]
        family = config["view_family"]
        expected = catalog_entry("plan-r16-epoch6" if family == "plan" else "original-3-class")
        assert config["model_reference"]["key"] == expected["key"]
        assert config["model_reference"]["sha256"] == expected["sha256"]
        assert config["model_reference"]["family"] == ("plan_v1" if family == "plan" else "elevation_v2")


@pytest.mark.parametrize("fields", [
    {"elevation_model_ref": "plan-r16-epoch6"},
    {"plan_model_ref": "original-3-class"},
])
def test_cross_family_selection_is_rejected_before_creating_jobs(selectable_models, fields):
    _, _, sent = selectable_models
    with TestClient(app) as client:
        response = client.post("/documents", files={"file": ("mixed.pdf", drawing_set(), "application/pdf")},
                               data={"pages": "1,2", "sam_mode": "vision_yolo", **fields})
    assert response.status_code == 400
    assert "belongs to" in response.text
    assert sent == []


def test_legacy_elevation_selection_keeps_default_plan_checkpoint(selectable_models):
    from app.model_catalog import catalog_entry
    _, state, sent = selectable_models
    with TestClient(app) as client:
        response = client.post("/documents", files={"file": ("mixed.pdf", drawing_set(), "application/pdf")},
                               data={"pages": "1,2", "sam_mode": "vision_yolo", "model_ref": "original-3-class"})
    assert response.status_code == 200, response.text
    for job_id in sent:
        config = state.get(job_id)["config"]
        expected = catalog_entry("auto_latest", "plan_v1") if config["view_family"] == "plan" else catalog_entry("original-3-class")
        assert config["model_reference"]["key"] == expected["key"]


def test_original_vector_preview_is_available_before_inference_and_does_not_change_dpi(service):
    import xml.etree.ElementTree as ET
    storage, state, sent = service
    with TestClient(app) as client:
        document = client.post("/documents", files={"file": ("set.pdf", drawing_set(), "application/pdf")},
                               data={"sam_mode": "geometry_only", "dpi": 300}).json()
        before = state.get(sent[0])
        preview = client.get(f"/documents/{document['document_id']}/pages/1/drawing.svg")
        assert preview.status_code == 200
        svg = ET.fromstring(preview.content)
        assert svg.attrib["viewBox"] == "0 0 600 400"
        assert svg.findall(".//{http://www.w3.org/2000/svg}path")
        assert state.get(sent[0]) == before
        assert client.get(f"/jobs/{sent[0]}/drawing.svg").content == preview.content
        assert client.get(f"/documents/{document['document_id']}/pages/99/drawing.svg").status_code == 404
