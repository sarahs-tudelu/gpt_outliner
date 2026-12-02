from types import SimpleNamespace
import sys

import pytest
from PIL import Image

from app.config import Settings
from app.pipeline import yolo
from app.services.runpod_inference import _validated_output


def test_gpu_required_fails_before_loading_on_cpu(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    monkeypatch.setattr(yolo, "_load_yolo_model", lambda *_: pytest.fail("CPU must never load YOLO"))
    with pytest.raises(RuntimeError, match="CPU inference is prohibited"):
        yolo.run_yolo_segmentation(Image.new("RGB", (8, 8)), {"dpi": 72},
                                   Settings(yolo_enabled=True, yolo_require_cuda=True))


def test_prediction_explicitly_selects_gpu_and_checks_actual_device():
    calls = []
    model = SimpleNamespace(predict=lambda **kwargs: calls.append(kwargs) or [],
                            predictor=SimpleNamespace(device=SimpleNamespace(type="cuda")))
    yolo._predict(model, [], Settings(yolo_require_cuda=True), imgsz=2560)
    assert calls[0]["device"] == 0
    assert calls[0]["half"] is False
    model.predictor.device.type = "cpu"
    with pytest.raises(RuntimeError, match="did not execute on CUDA"):
        yolo._predict(model, [], Settings(yolo_require_cuda=True), imgsz=2560)


@pytest.mark.parametrize("metrics", [{}, {"yolo_device": "cpu", "yolo_gpu_name": "CPU"}])
def test_cpu_or_unattested_result_is_rejected(metrics):
    result = {"status": "COMPLETED", "output": {"geojson": {"type": "FeatureCollection"},
              "overlay_base64": "", "metrics": metrics}}
    with pytest.raises(RuntimeError, match="CUDA GPU"):
        _validated_output(result, None, require_cuda=True)


def test_hybrid_pipeline_routes_yolo_remotely_without_loading_local_weights(monkeypatch, tmp_path):
    import fitz
    from app.model_catalog import catalog_entry, catalog_reference
    from app.models import JobConfig, JobRecord
    from app.pipeline import runner
    from app.services import runpod_inference
    from app.state import FileStateStore, utc_now
    from app.storage import LocalObjectStorage

    settings = Settings(data_dir=tmp_path, yolo_enabled=True, sam3_enabled=False,
                        runpod_serverless_enabled=True)
    storage = LocalObjectStorage(settings.object_root)
    state = FileStateStore(settings.state_path)
    config = JobConfig(job_id="hybrid-gpu", pdf_key="input.pdf", page_number=1, dpi=72,
                       sam_mode="hybrid_vision_sam3",
                       model_reference=catalog_reference(catalog_entry("original-3-class"), "gpu"))
    state.put(JobRecord(job_id=config.job_id, config=config, created_at=utc_now(), updated_at=utc_now()).model_dump(mode="json"))
    with fitz.open() as pdf:
        pdf.new_page(width=100, height=100)
        storage.put_bytes("input.pdf", pdf.tobytes(), "application/pdf")
    calls = []
    monkeypatch.setattr(runpod_inference, "run_remote_yolo_parts", lambda *args: (
        calls.append(args[1].sam_mode) or [], ["GPU inference"], {"yolo_device": "cuda:0"}))
    monkeypatch.setattr(runner, "materialize_yolo_weight", lambda *_: pytest.fail("No local model download"))
    monkeypatch.setattr(runner, "run_yolo_segmentation", lambda *_args, **_kwargs: pytest.fail("No local YOLO"))
    runner.run_pipeline_job(config.job_id, settings, storage, state)
    assert calls == ["hybrid_vision_sam3"]
    completed = state.get(config.job_id)
    assert completed["status"] == "completed"
    assert completed["metrics"]["yolo_device"] == "cuda:0"


@pytest.mark.parametrize("warmup", [True, False])
def test_extraction_uses_embedded_canopy_without_requeue(monkeypatch, warmup):
    import os
    from workers.runpod import vectrim_gpu_handler as worker

    calls = []
    monkeypatch.setattr(worker, "_start_canopy", lambda: calls.append("start"))
    monkeypatch.setattr(worker, "_stop_canopy", lambda: calls.append("stop"))
    monkeypatch.setenv("CANOPY_API_URL", "https://previous-api.example")
    monkeypatch.setenv("VECTRIM_CANOPY_OUTLINER_API_URL", "https://previous-api.example")
    def extraction(job):
        assert os.environ["CANOPY_API_URL"] == worker.LOCAL_API
        assert os.environ["VECTRIM_CANOPY_OUTLINER_API_URL"] == worker.LOCAL_API
        calls.append("extraction")
        return {"ok": True}
    monkeypatch.setitem(sys.modules, "app.vectrim.runpod_handler", SimpleNamespace(handler=extraction))
    assert worker.handler({"input": {"warmup": warmup}}) == {"ok": True}
    assert calls == (["start", "extraction"] if warmup else ["start", "extraction", "stop"])


def test_gpu_wrapper_forwards_yolo_to_loopback(monkeypatch):
    import io
    import json
    from workers.runpod import vectrim_gpu_handler as worker

    monkeypatch.setattr(worker, "_start_canopy", lambda: None)
    job = {"id": "job", "input": {"operation": "canopy_yolo", "pdf_base64": "pdf"}}
    def forward(req, timeout):
        assert req.full_url == worker.LOCAL_API + "/gpu-inference"
        assert json.loads(req.data) == job
        return io.BytesIO(b'{"metrics":{"yolo_device":"cuda:0"}}')
    monkeypatch.setattr(worker.request, "urlopen", forward)
    assert worker.handler(job)["metrics"]["yolo_device"] == "cuda:0"


def test_baked_gpu_checkpoint_verification_does_not_download(monkeypatch, tmp_path):
    import hashlib
    from app import model_weights
    from app.models import ModelReference

    checkpoint = tmp_path / "verified.pt"
    checkpoint.write_bytes(b"checkpoint")
    digest = hashlib.sha256(b"checkpoint").hexdigest()
    entry = {"filename": checkpoint.name, "sha256": digest, "size": 10}
    monkeypatch.setattr(model_weights, "catalog_entry", lambda _: entry)
    monkeypatch.setattr(model_weights, "_s3", lambda _: pytest.fail("No S3 download"))
    reference = ModelReference(bucket="runpod", key="key", uri="runpod://gpu/key", etag=digest, sha256=digest, size=10)
    settings = Settings(runpod_model_catalog_enabled=True, yolo_require_cuda=True,
                        yolo_model_path=tmp_path / "default.pt")
    assert model_weights.materialize_yolo_weight(settings, reference) == checkpoint
    with pytest.raises(ValueError, match="identity"):
        model_weights.materialize_yolo_weight(settings, reference.model_copy(update={"sha256": "wrong"}))
