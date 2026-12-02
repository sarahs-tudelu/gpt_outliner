from __future__ import annotations

import json
import multiprocessing
import queue
import threading
from pathlib import Path
from types import SimpleNamespace

import fitz
import numpy as np

from app.services.runpod_inference import _single_page_artifacts
from app.state import FileStateStore
from app.services.job_status import mark_job_for_retry
from fastapi import HTTPException
import pytest
from workers.geometry import worker


def _write_process(path, index, ready):
    state = FileStateStore(Path(path))
    ready.wait(timeout=20)
    for number in range(30):
        state.put({'job_id': f'{index}-{number}', 'status': 'queued'})
        def increment(record):
            record['count'] += 1
        state.update('counter', increment)


def test_api_and_worker_processes_do_not_lose_job_updates(tmp_path):
    path = tmp_path / 'jobs.json'
    state = FileStateStore(path)
    state.put({'job_id': 'counter', 'count': 0})
    context = multiprocessing.get_context('spawn')
    barrier = context.Barrier(4)
    processes = [context.Process(target=_write_process, args=(str(path), i, barrier)) for i in range(4)]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=30)
        assert process.exitcode == 0
    assert state.get('counter')['count'] == 120
    assert len(json.loads(path.read_text())) == 121


def test_retry_clears_failure_and_rejects_duplicate_dispatch(tmp_path):
    state = FileStateStore(tmp_path / 'jobs.json')
    state.put({'job_id': 'failed', 'status': 'failed', 'error': 'Too big', 'operational_warnings': ['Too big']})
    retried = mark_job_for_retry('failed', state)
    assert retried['error'] is None
    assert retried['operational_warnings'] == []
    with pytest.raises(HTTPException) as caught:
        mark_job_for_retry('failed', state)
    assert caught.value.status_code == 409


def test_oversized_page_is_losslessly_rendered_with_original_dimensions():
    rng = np.random.default_rng(7)
    samples = rng.integers(0, 256, size=(800, 800, 3), dtype=np.uint8).tobytes()
    pixmap = fitz.Pixmap(fitz.csRGB, 800, 800, samples, False)
    with fitz.open() as source:
        page = source.new_page(width=72, height=72)
        page.insert_image(page.rect, pixmap=pixmap)
        original = source.tobytes()
    # Source image is ~1.9MB; the inference view at 200 DPI fits losslessly.
    pdf, png = _single_page_artifacts(original, 1, 200, max_pdf_bytes=500_000)
    assert len(pdf) < 500_000
    with fitz.open(stream=pdf, filetype='pdf') as result:
        assert tuple(result[0].rect) == (0, 0, 72, 72)
        rendered = result[0].get_pixmap(matrix=fitz.Matrix(200 / 72, 200 / 72), alpha=False)
        expected = fitz.Pixmap(png)
        assert rendered.width == expected.width == 200
        assert rendered.height == expected.height == 200
        assert rendered.digest == expected.digest


def test_dispatcher_runs_jobs_concurrently_with_a_bounded_limit(monkeypatch):
    messages = queue.Queue()
    for number in range(3):
        messages.put(SimpleNamespace(body={'job_id': str(number)}))
    release = threading.Event()
    two_started = threading.Event()
    three_started = threading.Event()
    stop = threading.Event()
    started = []
    finished = []
    def receive(wait_seconds):
        try:
            return messages.get(timeout=0.01)
        except queue.Empty:
            return None
    def handle(message, *_args):
        started.append(message.body['job_id'])
        if len(started) == 2:
            two_started.set()
        if len(started) == 3:
            three_started.set()
            stop.set()
        assert release.wait(timeout=10)
    monkeypatch.setattr(worker, '_handle_message', handle)
    monkeypatch.setattr(worker, '_refresh_yolo_weights_when_due', lambda *a: 0)
    monkeypatch.setattr(worker, '_watch_sam_batch_when_due', lambda *a: 0)
    settings = SimpleNamespace(runpod_serverless_enabled=True, geometry_worker_concurrency=2)
    work_queue = SimpleNamespace(receive=receive, delete=lambda m: finished.append(m.body['job_id']))
    thread = threading.Thread(target=worker._dispatch_messages, args=(work_queue, settings, None, None, stop))
    thread.start()
    try:
        assert two_started.wait(timeout=5)
        assert not three_started.is_set()
        release.set()
        thread.join(timeout=10)
        assert not thread.is_alive()
        assert sorted(finished) == ['0', '1', '2']
    finally:
        release.set()
        stop.set()
        thread.join(timeout=10)
