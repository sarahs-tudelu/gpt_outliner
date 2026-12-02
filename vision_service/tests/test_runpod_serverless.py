from __future__ import annotations

import base64
import importlib.util
from pathlib import Path


def _handler_module():
    path = Path(__file__).resolve().parents[1] / "workers" / "runpod" / "handler.py"
    spec = importlib.util.spec_from_file_location("canopy_runpod_handler", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_runpod_handler_returns_pipeline_artifacts(monkeypatch) -> None:
    module = _handler_module()

    def fake_pipeline(job_id, _settings, storage, state, *, model_path_override):
        assert model_path_override == module.MODEL_PATH
        overlay_key = f"jobs/{job_id}/overlay.png"
        storage.put_bytes(overlay_key, b"png", "image/png")

        def complete(record):
            record["status"] = "completed"
            record["artifacts"]["overlay"] = overlay_key
            record["metrics"] = {"pipeline_seconds": 1.25}

        state.update(job_id, complete)
        return {"type": "FeatureCollection", "features": []}

    monkeypatch.setattr(module, "run_pipeline_job", fake_pipeline)
    monkeypatch.setattr(module, "cuda_model_metrics", lambda _: {"yolo_device": "cuda:0", "yolo_gpu_name": "Test GPU"})
    result = module.handler(
        {
            "id": "serverless/test",
            "input": {
                "pdf_base64": base64.b64encode(b"%PDF-1.4\n%%EOF\n").decode("ascii"),
                "dpi": 200,
                "text_prompts": ["canopy"],
            },
        }
    )

    assert result["geojson"]["type"] == "FeatureCollection"
    assert base64.b64decode(result["overlay_base64"]) == b"png"
    assert result["metrics"]["pipeline_seconds"] == 1.25


def test_runpod_handler_rejects_non_pdf_payload() -> None:
    module = _handler_module()
    invalid = base64.b64encode(b"not a pdf").decode("ascii")

    try:
        module.handler({"input": {"pdf_base64": invalid}})
    except ValueError as error:
        assert "must contain a PDF" in str(error)
    else:
        raise AssertionError("invalid payload should fail")
