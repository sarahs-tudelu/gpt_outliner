import base64
import hashlib
from io import BytesIO
from types import SimpleNamespace

import fitz
import pytest

from app.remote_errors import safe_error_detail
from app.services import runpod_inference
from app.state import FileStateStore
from app.storage import LocalObjectStorage, S3ObjectStorage
from test_runpod_inference import _settings, _record, _pdf_bytes, _png_bytes
from test_runpod_serverless import _handler_module


URL = "https://private-bucket.s3.us-east-1.amazonaws.com/page.pdf?X-Amz-Signature=private"


def test_large_page_uses_checksum_bound_object_without_losing_native_text(monkeypatch, tmp_path):
    settings = _settings(tmp_path)
    settings.runpod_max_pdf_bytes = 100
    storage = LocalObjectStorage(settings.object_root)
    monkeypatch.setattr(storage, "signed_read_url", lambda key, expires: URL)
    state = FileStateStore(settings.state_path)
    record = _record("large-page")
    state.put(record.model_dump(mode="json"))
    storage.put_bytes(record.config.pdf_key, _pdf_bytes())

    def post(_settings, payload):
        value = payload["input"]
        assert "pdf_base64" not in value
        assert value["pdf_url"] == URL
        pdf = storage.get_bytes("jobs/large-page/runpod-input.pdf")
        assert len(pdf) == value["pdf_size"]
        assert hashlib.sha256(pdf).hexdigest() == value["pdf_sha256"]
        with fitz.open(stream=pdf, filetype="pdf") as document:
            assert len(document) == 1
            assert "second page" in document[0].get_text()
        return {"id": "remote-id", "status": "COMPLETED", "output": {
            "geojson": {"type": "FeatureCollection", "features": []},
            "overlay_base64": base64.b64encode(_png_bytes()).decode(),
            "model_reference": record.config.model_reference.model_dump(mode="json"),
            "metrics": {"yolo_device": "cuda:0", "yolo_gpu_name": "test"}}}

    monkeypatch.setattr(runpod_inference, "_post_runpod", post)
    assert runpod_inference.try_runpod_job(record.job_id, settings, storage, state)
    assert state.get(record.job_id)["status"] == "completed"
    assert state.get(record.job_id)["metrics"]["input_transport"] == "signed_object"


def test_s3_url_is_short_lived_and_scoped_to_object():
    storage = S3ObjectStorage.__new__(S3ObjectStorage)
    storage.bucket = "private-bucket"
    calls = []
    storage.client = SimpleNamespace(generate_presigned_url=lambda *a, **kw: calls.append((a, kw)) or URL)
    assert storage.signed_read_url("jobs/id/runpod-input.pdf", 1500) == URL
    assert calls == [(("get_object",), {"Params": {"Bucket": "private-bucket", "Key": "jobs/id/runpod-input.pdf"}, "ExpiresIn": 1500})]


def payload(data=b"%PDF-1.4\n%%EOF\n", **changes):
    return {"pdf_url": URL, "pdf_size": len(data), "pdf_sha256": hashlib.sha256(data).hexdigest(), **changes}


def test_download_verifies_content_and_bounds_reads(monkeypatch):
    module = _handler_module()
    data = b"%PDF-1.4\n%%EOF\n"
    class Response(BytesIO):
        def read(self, size):
            assert size == len(data) + 1
            return super().read(size)
    monkeypatch.setattr(module.request, "build_opener", lambda *_: SimpleNamespace(open=lambda *_a, **_kw: Response(data)))
    assert module._download_pdf(payload(data)) == data
    with pytest.raises(ValueError, match="checksum"):
        module._download_pdf(payload(data, pdf_sha256="0" * 64))


@pytest.mark.parametrize("url", ["http://private-bucket.s3.amazonaws.com/a", "https://localhost/a",
    "https://private-bucket.s3.amazonaws.com.evil.test/a", "https://user@private-bucket.s3.amazonaws.com/a",
    "https://private-bucket.s3.amazonaws.com:8080/a", "https://169.254.169.254/a"])
def test_download_rejects_arbitrary_network_targets(url):
    with pytest.raises(ValueError, match="HTTPS S3"):
        _handler_module()._download_pdf(payload(pdf_url=url))


@pytest.mark.parametrize("changes", [{"pdf_size": 0}, {"pdf_size": True}, {"pdf_size": 64 * 1024 * 1024 + 1},
    {"pdf_sha256": "bad"}, {"pdf_base64": "both"}])
def test_download_rejects_invalid_transport_metadata(changes):
    with pytest.raises(ValueError):
        _handler_module()._download_pdf(payload(**changes))


def test_download_never_echoes_signed_credentials(monkeypatch):
    module = _handler_module()
    def fail(*args, **kwargs):
        raise RuntimeError(URL)
    monkeypatch.setattr(module.request, "build_opener", lambda *_: SimpleNamespace(open=fail))
    with pytest.raises(RuntimeError, match=r"^PDF object download failed \(RuntimeError\)$"):
        module._download_pdf(payload())
    with pytest.raises(ValueError, match="redirects"):
        module._NoRedirect().redirect_request(None, None, 302, "", {}, "https://localhost")


@pytest.mark.parametrize("failure", [{"error": {"message": "Omitted caption family"}},
    {"output": {"error": "Omitted caption family"}},
    {"error": '{"error_message":"Omitted caption family","error_traceback":"irrelevant trace"}'}])
def test_provider_failure_keeps_actionable_reason(failure):
    with pytest.raises(RuntimeError, match="job remote-id.*Omitted caption family"):
        runpod_inference._validated_output({"id": "remote-id", "status": "FAILED", **failure}, None)


def test_error_redaction_and_length():
    result = safe_error_detail({"message": 'failure ' + URL + ' sk-private Bearer private api_key="private" {"token":"private"}'})
    assert "private" not in result
    assert "failure" in result
    assert len(safe_error_detail("x" * 2000)) == 1000


def test_json_encoded_sdk_error_omits_trace_and_still_redacts():
    result = safe_error_detail({'error': '{"error_message":"bad Bearer private", "error_traceback":"internal trace"}'})
    assert result == 'bad Bearer [redacted]'
    recursive = {}
    recursive['error'] = recursive
    assert safe_error_detail(recursive) == ''


def test_failed_provider_id_and_detail_are_persisted(monkeypatch, tmp_path):
    settings = _settings(tmp_path)
    storage = LocalObjectStorage(settings.object_root)
    state = FileStateStore(settings.state_path)
    record = _record("failed-provider")
    state.put(record.model_dump(mode="json"))
    storage.put_bytes(record.config.pdf_key, _pdf_bytes())
    monkeypatch.setattr(runpod_inference, "_post_runpod", lambda *_: {
        "id": "remote-id", "status": "FAILED", "error": "Omitted caption family " + URL})
    runpod_inference.try_runpod_job(record.job_id, settings, storage, state)
    failed = state.get(record.job_id)
    assert failed["metrics"]["runpod_job_id"] == "remote-id"
    assert "Omitted caption family" in failed["error"]
    assert "Signature" not in failed["error"]
