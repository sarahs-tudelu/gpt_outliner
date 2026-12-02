from __future__ import annotations

from io import BytesIO

import fitz
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import dependencies
from app.api import routes
from app.config import Settings
from app.main import app
from app.models import ModelReference
from app.services import corrections, documents, job_records
from app.state import FileStateStore
from app.storage import LocalObjectStorage


def mixed_sheet(primary="elevation"):
    with fitz.open() as pdf:
        page = pdf.new_page(width=600, height=400)
        captions = ["FLOOR PLAN", "NORTH ELEVATION"]
        if primary == "plan":
            captions.reverse()
        page.insert_text((100, 150), captions[0])
        page.insert_text((420, 360), captions[1])
        return pdf.tobytes()


@pytest.fixture
def service(monkeypatch, tmp_path):
    settings = Settings(data_dir=tmp_path, run_inline=False, yolo_remote_enabled=False,
                        runpod_serverless_enabled=False, runpod_model_catalog_enabled=False,
                        view_localization_enabled=False, text_fallback_enabled=False,
                        yolo_plan_model_path=tmp_path / "plan.pt")
    settings.yolo_plan_model_path.touch()
    storage = LocalObjectStorage(settings.object_root)
    state = FileStateStore(settings.state_path)
    for module in [routes, documents, job_records, corrections]:
        monkeypatch.setattr(module, "storage", lambda: storage)
        monkeypatch.setattr(module, "state", lambda: state)
    for module in [routes, job_records, dependencies]:
        monkeypatch.setattr(module, "settings", lambda: settings)
    dispatched = []
    monkeypatch.setattr(routes, "_dispatch_job", lambda job_id, tasks: dispatched.append(job_id))
    with TestClient(app) as client:
        yield client, storage, state, dispatched, settings


def upload(service, primary="elevation", **data):
    response = service[0].post("/documents", files={"file": ("mixed.pdf", mixed_sheet(primary), "application/pdf")},
                               data={"sam_mode": "vision_yolo", **data})
    assert response.status_code == 200, response.text
    return response.json()


def test_failed_split_still_queues_both_family_jobs(service, monkeypatch):
    from app.pipeline import view_localization
    service[4].view_localization_enabled = True
    monkeypatch.setenv('OPENAI_API_KEY', 'fixture')
    monkeypatch.setattr(view_localization, 'read_view_regions', lambda *_: {'complete': False, 'views': []})
    document = upload(service)
    page = document['pages'][0]
    jobs = [service[2].get(job_id) for job_id in documents.page_job_ids(page)]
    assert {job['config']['view_family'] for job in jobs} == {'plan', 'elevation'}
    assert page['view_localization']['coverage'] == 'full_page_dual'
    assert not page['view_localization']['complete']
    assert 'view_regions' not in page


def complete(service, job_id, *, with_render=False):
    _, storage, state, _, _ = service
    family = state.get(job_id)["config"]["view_family"]
    y = 100 if family == "plan" else 230
    feature = {"type": "Feature", "id": "det-001",
               "geometry": {"type": "Polygon", "coordinates": [[[100, y], [250, y], [250, y+20], [100, y+20], [100, y]]]},
               "properties": {"class": "projection_candidate" if family == "plan" else "canopy",
                              "confidence": .8, "system_type": "wall_borne_ambiguous", "needs_review": True,
                              "bbox_pdf": [100, y, 250, y+20], "diagnostics": {}}}
    key = f"jobs/{job_id}/result.geojson"
    storage.put_json(key, {"type": "FeatureCollection", "features": [feature]})
    artifacts = {"result": key}
    if with_render:
        with fitz.open(stream=mixed_sheet(), filetype="pdf") as pdf:
            png = pdf[0].get_pixmap(dpi=state.get(job_id)["config"]["dpi"]).tobytes("png")
        artifacts["page_render"] = f"jobs/{job_id}/page.png"
        storage.put_bytes(artifacts["page_render"], png, "image/png")
    state.update(job_id, lambda record: record.update(status="completed", progress=100, artifacts=artifacts))
    return key


@pytest.mark.parametrize("primary", ["elevation", "plan"])
@pytest.mark.parametrize("mode", ["vision_yolo", "hybrid_vision_sam3"])
def test_mixed_sheet_creates_two_family_jobs_but_one_document_page(service, primary, mode):
    document = upload(service, primary, sam_mode=mode)
    _, _, state, dispatched, _ = service
    assert len(document["pages"]) == 1
    page = document["pages"][0]
    assert len(page["supplemental_jobs"]) == 1
    records = [state.get(job_id) for job_id in documents.page_job_ids(page)]
    assert dispatched == [record["job_id"] for record in records]
    assert [record["config"]["view_family"] for record in records] == [primary, "plan" if primary == "elevation" else "elevation"]
    assert [record["config"]["sam_mode"] for record in records] == [mode, "vision_yolo"]
    assert len({record["config"]["pdf_key"] for record in records}) == 1
    assert len({record["config"]["document_context_key"] for record in records}) == 1


@pytest.mark.parametrize("data", [{"view_family": "elevation"}, {"view_family": "plan"}, {"sam_mode": "geometry_only"}])
def test_explicit_family_and_nonvision_requests_do_not_create_supplemental_jobs(service, data):
    document = upload(service, **data)
    assert document["pages"][0]["supplemental_jobs"] == []
    assert len(service[3]) == 1


@pytest.mark.parametrize("primary", ["elevation", "plan"])
def test_unconfigured_plan_checkpoint_cannot_silently_omit_mixed_plan_views(service, primary):
    service[4].yolo_plan_model_path = None
    response = service[0].post("/documents", files={"file": ("mixed.pdf", mixed_sheet(primary), "application/pdf")},
                               data={"sam_mode": "vision_yolo"})
    assert response.status_code == 400
    assert "no plan_v1 checkpoint" in response.json()["detail"]
    assert service[3] == []


def test_each_family_checkpoint_is_resolved_once_and_pinned_to_its_own_job(service, monkeypatch):
    calls = []
    def resolve(ref, mode, family):
        calls.append((ref, family))
        name = "plan_v1" if family == "plan" else "elevation_v2"
        return ModelReference(bucket="test", key=f"{name}.pt", uri=f"s3://test/{name}.pt", family=name, etag=name, size=1)
    monkeypatch.setattr(documents, "_resolve_job_model", resolve)
    monkeypatch.setattr(job_records, "_resolve_job_model", lambda *args: pytest.fail("Pinned references must be reused"))
    document = upload(service, model_ref="chosen-elevation")
    assert calls == [("chosen-elevation", "elevation"), (None, "plan")]
    records = [service[2].get(job_id) for job_id in documents.page_job_ids(document["pages"][0])]
    assert [record["config"]["model_reference"]["family"] for record in records] == ["elevation_v2", "plan_v1"]


def test_supplemental_progress_and_completion_are_aggregated_without_mutating_source_features(service):
    document = upload(service)
    client, storage, state, _, _ = service
    main, extra = documents.page_job_ids(document["pages"][0])
    main_key = complete(service, main)
    state.update(extra, lambda record: record.update(status="running", progress=40))
    path = f"/documents/{document['document_id']}"
    status = client.get(path).json()
    assert status["status"] == status["pages"][0]["status"] == "running"
    assert status["progress"] == status["pages"][0]["progress"] == 70
    assert status["pages"][0]["job"]["status"] == "completed"
    extra_key = complete(service, extra)
    original = {key: storage.get_bytes(key) for key in [main_key, extra_key]}
    result = client.get(path + "/result").json()
    assert result["context_complete"]
    features = result["pages"][0]["features"]
    assert [feature["id"] for feature in features] == ["det-001", "plan:det-001"]
    assert [feature["properties"]["diagnostics"]["view_family"] for feature in features] == ["elevation", "plan"]
    assert [feature["properties"]["source_job_id"] for feature in features] == [main, extra]
    assert [feature["properties"]["source_feature_id"] for feature in features] == ["det-001", "det-001"]
    assert all(storage.get_bytes(key) == value for key, value in original.items())


@pytest.mark.parametrize("failed_index", [0, 1])
def test_one_failed_pass_keeps_other_results_and_overlay_available(service, failed_index):
    document = upload(service)
    client, _, state, _, _ = service
    jobs = documents.page_job_ids(document["pages"][0])
    state.update(jobs[failed_index], lambda record: record.update(status="failed"))
    complete(service, jobs[1-failed_index], with_render=True)
    path = f"/documents/{document['document_id']}"
    result = client.get(path + "/result").json()
    assert result["status"] == "partial" and not result["context_complete"]
    features = result["pages"][0]["features"]
    assert len(features) == 1
    assert features[0]["properties"]["needs_review"]
    assert "document_context_incomplete" in features[0]["properties"]["diagnostics"]["review_reasons"]
    response = client.get(path + "/pages/1/overlay")
    assert response.status_code == 200
    assert Image.open(BytesIO(response.content)).format == "PNG"


def test_corrections_resolve_supplemental_feature_ids_to_the_correct_source_job(service):
    document = upload(service)
    client, storage, _, _, _ = service
    main, extra = documents.page_job_ids(document["pages"][0])
    main_key, extra_key = complete(service, main), complete(service, extra)
    original = storage.get_bytes(main_key)
    response = client.post(f"/documents/{document['document_id']}/pages/1/correct", json={
        "corrections": [{"feature_id": "plan:det-001", "confidence": .95}], "note": "Reviewed plan outline"})
    assert response.status_code == 200, response.text
    assert response.json()["corrected_jobs"] == [extra]
    assert storage.get_bytes(main_key) == original
    assert storage.get_json(extra_key)["features"][0]["properties"]["confidence"] == .95
    saved = storage.get_json(f"jobs/{extra}/corrections.json")
    assert saved["note"] == "Reviewed plan outline"
    assert saved["corrections"]["corrections"][0]["feature_id"] == "det-001"


def test_unknown_correction_is_rejected_before_any_source_artifact_changes(service):
    document = upload(service)
    client, storage, _, _, _ = service
    keys = [complete(service, job_id) for job_id in documents.page_job_ids(document["pages"][0])]
    originals = [storage.get_bytes(key) for key in keys]
    response = client.post(f"/documents/{document['document_id']}/pages/1/correct", json={"corrections": [
        {"feature_id": "det-001", "delete": True}, {"feature_id": "plan:other-page-id", "delete": True}]})
    assert response.status_code == 400
    assert [storage.get_bytes(key) for key in keys] == originals


def test_retry_dispatches_only_failed_pass_and_retains_completed_pass(service):
    document = upload(service)
    client, storage, state, dispatched, _ = service
    main, extra = documents.page_job_ids(document["pages"][0])
    key = complete(service, main)
    original = storage.get_bytes(key)
    state.update(extra, lambda record: record.update(status="failed", errors=["test failure"]))
    dispatched.clear()
    path = f"/documents/{document['document_id']}/pages/1/retry"
    response = client.post(path)
    assert response.status_code == 200, response.text
    assert response.json()["status"] == "running"
    assert dispatched == [extra]
    assert state.get(main)["status"] == "completed" and storage.get_bytes(key) == original
    assert state.get(extra)["status"] == "queued"
    assert client.post(path).status_code == 409
    assert dispatched == [extra]


def test_stale_active_pass_is_not_duplicated_by_retry(service, monkeypatch):
    document = upload(service)
    client, _, state, dispatched, _ = service
    main, extra = documents.page_job_ids(document["pages"][0])
    complete(service, main)
    state.update(extra, lambda record: record.update(status="running"))
    original_get_many = state.get_many
    def stale_get_many(job_ids):
        records = original_get_many(job_ids)
        if extra in records:
            records[extra]["updated_at"] = "2020-01-01T00:00:00Z"
        return records
    monkeypatch.setattr(state, "get_many", stale_get_many)
    assert documents.get_document(document["document_id"])["pages"][0]["supplemental_jobs"][0]["job"]["is_stale"]
    dispatched.clear()
    response = client.post(f"/documents/{document['document_id']}/pages/1/retry")
    assert response.status_code == 409
    assert dispatched == []


def test_missing_supplemental_job_is_reported_as_unavailable(service, monkeypatch):
    document = upload(service)
    client, _, state, _, _ = service
    main, extra = documents.page_job_ids(document["pages"][0])
    original_get_many = state.get_many
    monkeypatch.setattr(state, "get_many", lambda job_ids: {
        key: record for key, record in original_get_many(job_ids).items() if key != extra})
    assert client.get(f"/documents/{document['document_id']}").status_code == 503
