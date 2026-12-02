from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import fitz
import pytest
from fastapi import UploadFile
from fastapi.testclient import TestClient

from app import dependencies
from app.api import routes
from app.config import Settings
from app.main import app
from app.pipeline import document_context
from app.queue import LocalWorkQueue, QueueMessage, SqsWorkQueue
from app.services import documents, job_records
from app.services.runpod_inference import model_document_context
from app.state import FileStateStore
from app.storage import LocalObjectStorage
from workers.geometry import worker


@pytest.fixture
def queued_service(monkeypatch, tmp_path):
    config = Settings(data_dir=tmp_path, run_inline=False, yolo_remote_enabled=False,
                      runpod_serverless_enabled=False, runpod_model_catalog_enabled=False,
                      view_localization_enabled=False, text_fallback_enabled=False)
    store = LocalObjectStorage(config.object_root)
    state = FileStateStore(config.state_path)
    sent, deleted = [], []
    queue = SimpleNamespace(send=sent.append, delete=deleted.append)
    for module in [routes, documents, job_records, dependencies]:
        if hasattr(module, "storage"): monkeypatch.setattr(module, "storage", lambda: store)
        if hasattr(module, "state"): monkeypatch.setattr(module, "state", lambda: state)
        if hasattr(module, "settings"): monkeypatch.setattr(module, "settings", lambda: config)
    monkeypatch.setattr(routes, "queue", lambda: queue)
    monkeypatch.setattr(worker, "make_geometry_queue", lambda _: queue)
    with TestClient(app) as client:
        yield client, store, state, queue, sent, deleted, config


def source_pdf():
    with fitz.open() as pdf:
        page = pdf.new_page(width=600, height=400)
        page.insert_text((100, 300), "NORTH ELEVATION")
        return pdf.tobytes()


def upload(service, content=None, **options):
    response = service[0].post("/documents", files={"file": ("drawing.pdf", content or source_pdf(), "application/pdf")},
                              data={"sam_mode": "geometry_only", "defer_preparation": "true", **options})
    assert response.status_code == 202, response.text
    return response.json()


def test_upload_is_streamed_and_acknowledged_without_pdf_or_ai_work(queued_service, monkeypatch):
    async def no_full_read(*_): pytest.fail("Upload must not be copied wholesale into API memory")
    monkeypatch.setattr(UploadFile, "read", no_full_read)
    monkeypatch.setattr(documents, "extract_document_context", lambda *_args, **_kwargs: pytest.fail("Preparation belongs to the worker"))
    result = upload(queued_service)
    assert result["status"] == "preparing" and result["pages"] == []
    assert result["preparation"]["status"] == "queued"
    assert queued_service[4] == [{"job_id": result["document_id"], "operation": "prepare_document"}]
    assert queued_service[0].get(f"/documents/{result['document_id']}").json()["status"] == "preparing"
    assert queued_service[0].get(f"/documents/{result['document_id']}/result").status_code == 409


def test_worker_prepares_saved_file_dispatches_children_and_is_idempotent(queued_service, monkeypatch):
    client, store, state, queue, sent, deleted, config = queued_service
    result = upload(queued_service)
    request = QueueMessage(sent.pop(), "receipt")
    original = documents.extract_document_context
    def extract(source, numbers, **kwargs):
        assert isinstance(source, Path)
        return original(source, numbers, **kwargs)
    monkeypatch.setattr(documents, "extract_document_context", extract)
    worker._process_message(request, queue, config, store, state)
    completed = client.get(f"/documents/{result['document_id']}").json()
    assert completed["status"] == "queued" and len(completed["pages"]) == 1
    assert "preparation" not in completed
    assert len(sent) == 1 and deleted == [request]
    assert state.get(result["document_id"])["status"] == "completed"
    context = store.get_json(f"jobs/documents/{result['document_id']}/context.json")
    assert context["pages"][0]["inference_texts"]
    assert "inference_texts" not in completed["pages"][0]
    worker._process_message(request, queue, config, store, state)
    assert len(sent) == 1


def test_preparation_failure_is_visible_and_retry_reuses_saved_pdf(queued_service):
    client, store, state, queue, sent, _, config = queued_service
    result = upload(queued_service, b"not a readable PDF")
    worker._process_message(QueueMessage(sent.pop(), "failed"), queue, config, store, state)
    path = f"/documents/{result['document_id']}"
    failed = client.get(path).json()
    assert failed["status"] == "failed" and "readable PDF" in failed["error"]
    response = client.post(path + "/retry")
    assert response.status_code == 200 and response.json()["status"] == "preparing"
    assert len(sent) == 1 and sent[0]["job_id"] == result["document_id"]
    assert client.post(path + "/retry").status_code == 409


def test_native_context_never_decodes_images_for_text_extraction(monkeypatch):
    original = fitz.Page.get_text
    calls = []
    def get_text(page, option, *args, **kwargs):
        if option == "dict":
            assert kwargs["flags"] & fitz.TEXT_PRESERVE_IMAGES == 0
            calls.append(option)
        return original(page, option, *args, **kwargs)
    monkeypatch.setattr(fitz.Page, "get_text", get_text)
    context = document_context.extract_document_context(source_pdf(), [1])
    assert context["pages"][0]["view_family"] == "elevation" and calls


def test_embedded_inline_api_prepares_and_dispatches_without_queue_consumer(queued_service, monkeypatch):
    client, store, state, queue, sent, _, config = queued_service
    config.run_inline = True
    executed = []
    def run(job_id, *_):
        executed.append(job_id)
        state.update(job_id, lambda record: record.update(status="completed", progress=100))
    monkeypatch.setattr(routes, "run_pipeline_job", run)
    result = upload(queued_service)
    completed = client.get(f"/documents/{result['document_id']}").json()
    assert completed["status"] == "completed"
    assert executed == [completed["pages"][0]["job_id"]]
    assert sent == []


def test_embedded_inline_preparation_failure_and_retry_are_visible(queued_service, monkeypatch):
    client, store, state, queue, sent, _, config = queued_service
    config.run_inline = True
    result = upload(queued_service, b"invalid PDF")
    path = f"/documents/{result['document_id']}"
    assert client.get(path).json()["status"] == "failed"
    store.put_bytes(state.get(result["document_id"])["config"]["pdf_key"], source_pdf(), "application/pdf")
    monkeypatch.setattr(routes, "run_pipeline_job", lambda job_id, *_:
        state.update(job_id, lambda record: record.update(status="completed", progress=100)))
    assert client.post(path + "/retry").status_code == 200
    assert client.get(path).json()["status"] == "completed"
    assert sent == []


def test_gpu_context_keeps_cross_page_anchors_but_only_current_dense_text():
    context = {"pages": [{"page_number": number, "labels": [{"text": "CANOPY"}],
                           "inference_texts": [{"text": "dense local text"}], "view_regions": [{"id": "view"}]}
                          for number in [1, 2]]}
    slim = model_document_context(context, 2)
    assert slim["current_page_number"] == 2
    assert slim["pages"][0]["labels"] == context["pages"][0]["labels"]
    assert "inference_texts" not in slim["pages"][0] and "view_regions" not in slim["pages"][0]
    assert slim["pages"][1] == context["pages"][1]
    assert "inference_texts" in context["pages"][0]


def test_queue_lease_renewal_and_local_recovery(tmp_path):
    import os
    import time
    queue = LocalWorkQueue(tmp_path)
    queue.send({"job_id": "saved"})
    message = queue.receive(0)
    assert message
    old = time.time() - 1900
    os.utime(message.receipt, (old, old))
    queue.renew(message)
    assert Path(message.receipt).stat().st_mtime > old + 1800
    os.utime(message.receipt, (old, old))
    recovered = queue.receive(0)
    assert recovered and recovered.body == message.body
    calls = []
    sqs = SqsWorkQueue.__new__(SqsWorkQueue)
    sqs.queue_url = "queue"
    sqs.client = SimpleNamespace(change_message_visibility=lambda **kwargs: calls.append(kwargs))
    sqs.renew(QueueMessage({}, "receipt"))
    assert calls[0]["VisibilityTimeout"] == 1800
