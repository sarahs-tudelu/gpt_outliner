from __future__ import annotations

import base64
from io import BytesIO
from types import SimpleNamespace

import fitz
from PIL import Image

from app.config import Settings
from app.models import JobConfig, JobRecord, ModelReference
from app.services import runpod_inference
from app.state import FileStateStore, utc_now
from app.storage import LocalObjectStorage
from workers.geometry import worker as geometry_worker

MODEL_KEY = "training/yolo/checkpoints/canopy-yolo-default.pt"


def _settings(tmp_path) -> Settings:
    return Settings(
        data_dir=tmp_path,
        storage_backend="local",
        state_backend="file",
        queue_backend="local",
        runpod_serverless_enabled=True,
        runpod_api_key="secret",
        runpod_endpoint_id="endpoint",
        runpod_model_key=MODEL_KEY,
        runpod_timeout_seconds=30,
    )


def _pdf_bytes() -> bytes:
    document = fitz.open()
    document.new_page().insert_text((72, 72), "first page")
    document.new_page().insert_text((72, 72), "second page")
    payload = document.tobytes()
    document.close()
    return payload


def _png_bytes() -> bytes:
    output = BytesIO()
    Image.new("RGB", (8, 8), "white").save(output, format="PNG")
    return output.getvalue()


def _record(job_id: str, model_key: str = MODEL_KEY) -> JobRecord:
    reference = ModelReference(
        bucket="bucket",
        key=model_key,
        uri=f"s3://bucket/{model_key}",
        etag="etag",
        size=10,
    )
    now = utc_now()
    return JobRecord(
        job_id=job_id,
        config=JobConfig(
            job_id=job_id,
            pdf_key=f"jobs/{job_id}/input.pdf",
            page_number=2,
            dpi=200,
            sam_mode="vision_yolo",
            text_prompts=["canopy"],
            model_reference=reference,
        ),
        created_at=now,
        updated_at=now,
    )


def test_runpod_job_completes_with_standard_artifacts(monkeypatch, tmp_path) -> None:
    settings = _settings(tmp_path)
    storage = LocalObjectStorage(settings.object_root)
    state = FileStateStore(settings.state_path)
    record = _record("runpod")
    state.put(record.model_dump(mode="json"))
    storage.put_bytes(record.config.pdf_key, _pdf_bytes(), "application/pdf")
    captured: dict = {}

    def fake_post(_settings, payload):
        captured.update(payload)
        return {
            "id": "runpod-job",
            "status": "COMPLETED",
            "delayTime": 12,
            "executionTime": 345,
            "output": {
                "geojson": {"type": "FeatureCollection", "features": [{"id": "one"}]},
                "overlay_base64": base64.b64encode(_png_bytes()).decode("ascii"),
                "metrics": {"stage_timings_seconds": {"vision_yolo_segmentation": 0.3},
                            "yolo_device": "cuda:0", "yolo_gpu_name": "Test GPU"},
                "logs": ["remote log"],
                "operational_warnings": [],
                "model_reference": record.config.model_reference.model_dump(mode="json"),
            },
        }

    monkeypatch.setattr(runpod_inference, "_post_runpod", fake_post)

    assert runpod_inference.try_runpod_job("runpod", settings, storage, state)

    submitted_pdf = base64.b64decode(captured["input"]["pdf_base64"])
    submitted = fitz.open(stream=submitted_pdf, filetype="pdf")
    assert submitted.page_count == 1
    assert "second page" in submitted.load_page(0).get_text()
    submitted.close()

    completed = state.get("runpod")
    assert completed["status"] == "completed"
    assert completed["metrics"]["inference_provider"] == "runpod_serverless"
    assert completed["metrics"]["runpod_execution_ms"] == 345
    assert storage.exists("jobs/runpod/page.png")
    assert storage.exists("jobs/runpod/result.geojson")
    assert storage.exists("jobs/runpod/overlay.png")
    assert storage.exists("jobs/runpod/diagnostics.json")


def test_auto_plan_calibration_updates_saved_preview_and_job_dpi(monkeypatch, tmp_path):
    settings = _settings(tmp_path)
    storage = LocalObjectStorage(settings.object_root)
    state = FileStateStore(settings.state_path)
    record = _record("calibrated")
    state.put(record.model_dump(mode="json"))
    pdf = _pdf_bytes()
    storage.put_bytes(record.config.pdf_key, pdf, "application/pdf")
    monkeypatch.setattr(runpod_inference, "_post_runpod", lambda *_: {
        "status": "COMPLETED", "output": {
            "geojson": {"type": "FeatureCollection", "features": []},
            "overlay_base64": base64.b64encode(_png_bytes()).decode(),
            "model_reference": record.config.model_reference.model_dump(mode="json"),
            "metrics": {"inference_render_dpi": 300, "yolo_device": "cuda:0", "yolo_gpu_name": "Test GPU"}}})
    assert runpod_inference.try_runpod_job(record.job_id, settings, storage, state)
    completed = state.get(record.job_id)
    assert completed["status"] == "completed"
    assert completed["config"]["dpi"] == 300
    with fitz.open(stream=pdf, filetype="pdf") as source:
        expected = source[1].get_pixmap(dpi=300)
    with Image.open(BytesIO(storage.get_bytes(completed["artifacts"]["page_render"]))) as preview:
        assert preview.size == (expected.width, expected.height)


def test_runpod_failure_is_terminal_without_aws_fallback(monkeypatch, tmp_path) -> None:
    settings = _settings(tmp_path)
    storage = LocalObjectStorage(settings.object_root)
    state = FileStateStore(settings.state_path)
    record = _record("fallback")
    state.put(record.model_dump(mode="json"))
    storage.put_bytes(record.config.pdf_key, _pdf_bytes(), "application/pdf")
    monkeypatch.setattr(
        runpod_inference,
        "_post_runpod",
        lambda *_args: (_ for _ in ()).throw(RuntimeError("endpoint unavailable")),
    )

    assert runpod_inference.try_runpod_job("fallback", settings, storage, state)

    fallback = state.get("fallback")
    assert fallback["status"] == "failed"
    assert fallback["stage"] == "failed"
    assert any("endpoint unavailable" in warning for warning in fallback["operational_warnings"])


def test_runpod_rejects_checkpoint_not_baked_into_endpoint(monkeypatch, tmp_path) -> None:
    settings = _settings(tmp_path)
    storage = LocalObjectStorage(settings.object_root)
    state = FileStateStore(settings.state_path)
    record = _record("other", "training/yolo/checkpoints/runs/other/model.pt")
    state.put(record.model_dump(mode="json"))
    storage.put_bytes(record.config.pdf_key, _pdf_bytes(), "application/pdf")
    monkeypatch.setattr(
        runpod_inference,
        "_post_runpod",
        lambda *_args: (_ for _ in ()).throw(AssertionError("RunPod must be skipped")),
    )

    assert runpod_inference.try_runpod_job("other", settings, storage, state)
    assert state.get("other")["status"] == "failed"


def test_geometry_worker_uses_aws_only_after_runpod_declines(monkeypatch) -> None:
    message = SimpleNamespace(body={"job_id": "route"})
    state = SimpleNamespace(get=lambda _job_id: {"status": "queued"})
    calls: list[str] = []
    monkeypatch.setattr(geometry_worker, "submit_sam_batch", lambda *_args: False)
    monkeypatch.setattr(
        geometry_worker,
        "try_runpod_job",
        lambda *_args: calls.append("runpod") or False,
    )
    monkeypatch.setattr(
        geometry_worker,
        "run_pipeline_job",
        lambda *_args: calls.append("aws"),
    )

    geometry_worker._handle_message(message, SimpleNamespace(), SimpleNamespace(), state)

    assert calls == ["runpod", "aws"]


def test_geometry_worker_stops_after_runpod_completes(monkeypatch) -> None:
    message = SimpleNamespace(body={"job_id": "route"})
    state = SimpleNamespace(get=lambda _job_id: {"status": "queued"})
    calls: list[str] = []
    monkeypatch.setattr(geometry_worker, "submit_sam_batch", lambda *_args: False)
    monkeypatch.setattr(
        geometry_worker,
        "try_runpod_job",
        lambda *_args: calls.append("runpod") or True,
    )
    monkeypatch.setattr(
        geometry_worker,
        "run_pipeline_job",
        lambda *_args: calls.append("aws"),
    )

    geometry_worker._handle_message(message, SimpleNamespace(), SimpleNamespace(), state)

    assert calls == ["runpod"]


def test_runpod_async_request_polls_until_completed(monkeypatch, tmp_path) -> None:
    settings = _settings(tmp_path)
    responses = iter(
        [
            {"id": "remote-job", "status": "IN_QUEUE"},
            {"id": "remote-job", "status": "IN_QUEUE"},
            {"id": "remote-job", "status": "COMPLETED", "output": {}},
        ]
    )
    operations: list[str] = []

    def fake_request(_settings, operation, payload=None):
        operations.append(operation)
        return next(responses)

    monkeypatch.setattr(runpod_inference, "_runpod_request", fake_request)
    monkeypatch.setattr(runpod_inference.time, "sleep", lambda _seconds: None)

    result = runpod_inference._post_runpod(settings, {"input": {}})

    assert result["status"] == "COMPLETED"
    assert operations == ["run", "status/remote-job", "status/remote-job"]


def test_runpod_async_request_cancels_after_queue_timeout(monkeypatch, tmp_path) -> None:
    settings = _settings(tmp_path)
    settings.runpod_queue_timeout_seconds = 1
    operations: list[str] = []
    clock = iter([0.0, 2.0])

    def fake_request(_settings, operation, payload=None):
        operations.append(operation)
        if operation == "run":
            return {"id": "remote-job", "status": "IN_QUEUE"}
        return {"id": "remote-job", "status": "IN_QUEUE"}

    monkeypatch.setattr(runpod_inference, "_runpod_request", fake_request)
    monkeypatch.setattr(runpod_inference.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(runpod_inference.time, "sleep", lambda _seconds: None)

    try:
        runpod_inference._post_runpod(settings, {"input": {}})
    except TimeoutError as error:
        assert "remained queued" in str(error)
    else:
        raise AssertionError("queued job should time out")

    assert operations == ["run", "status/remote-job", "cancel/remote-job"]
