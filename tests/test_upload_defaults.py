"""Upload origin selects the default, and indexing leads to exactly one takeoff."""
import asyncio
import importlib
import threading

import pytest
from fastapi.testclient import TestClient

from canopy.db import Ledger
from scripts.create_demo import create


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    module = importlib.import_module('canopy.app')
    monkeypatch.setattr(module, 'ledger', Ledger(tmp_path/'ledger'))
    monkeypatch.setattr(module, 'jobs', {})
    monkeypatch.setenv('CANOPY_REMOTE', '0')
    monkeypatch.setenv('CANOPY_BUILDER_TOKEN', 'test-token')
    pdf = create(tmp_path/'test.pdf').read_bytes()
    return module, {'file': ('test.pdf', pdf, 'application/pdf')}


@pytest.mark.parametrize('remote', [False, True])
def test_atlas_upload_automatically_runs_sol_without_vision(workspace, monkeypatch, remote):
    module, files = workspace
    import canopy.pipeline as pipeline
    import canopy.vision as vision
    # Use the real pipeline and vision guard, with only the paid model call stubbed.
    entered = threading.Event()
    release_index = threading.Event()
    model_calls = []

    async def takeoff(agents, db, pid, path, pages, digest):
        model_calls.append((pid, len(pages), pipeline.settings.takeoff_model))
        entered.set()
        await asyncio.Event().wait()

    async def no_catalog():
        raise AssertionError('SOL upload must not depend on VECTRIM')

    monkeypatch.setattr(pipeline, 'run_takeoff', takeoff)
    monkeypatch.setattr(vision, 'model_catalog', no_catalog)
    monkeypatch.delenv('VECTRIM_API_BASE_URL', raising=False)
    monkeypatch.delenv('VECTRIM_SERVICE_TOKEN', raising=False)
    monkeypatch.setattr(module, 'remote_mode', lambda: remote)
    if remote:
        original = module.run_pdf

        async def process(function, *args, **kwargs):
            if function is module.index_pdf:
                assert await asyncio.to_thread(release_index.wait, 5)
            return await original(function, *args, **kwargs)

        monkeypatch.setattr(module, 'run_pdf', process)
    with TestClient(module.app) as client:
        response = client.post('/api/projects', files=files, headers={'Authorization': 'Bearer test-token'})
        assert response.status_code == 201, response.text
        project = response.json()
        pid = project['id']
        assert project['vision_options'] == {'enabled': False}
        if remote:
            assert project['status'] == 'indexing' and project['analysis_queued']
            assert 'Sol takeoff queued' in project['stage']
            assert not entered.is_set()
            assert client.post(f'/api/projects/{pid}/analyze', headers={'Authorization': 'Bearer test-token'}).status_code == 409
        release_index.set()
        assert entered.wait(5)
        assert model_calls == [(pid, 3, 'gpt-6.1-sol')]
        saved = module.ledger.project(pid)
        assert saved['status'] == 'running' and saved['stage'].startswith('Sol is reading')
        assert 'vision' not in saved
        assert not any('YOLO' in e.get('message', '') for e in module.ledger.events(pid))
        assert client.post(f'/api/projects/{pid}/analyze', headers={'Authorization': 'Bearer test-token'}).status_code == 409
        assert client.post(f'/api/projects/{pid}/cancel', headers={'Authorization': 'Bearer test-token'}).json()['status'] == 'cancelled'


@pytest.mark.parametrize('endpoint, fields, expected', [
    ('/api/projects', {}, False),
    ('/api/projects', {'vision_enabled': 'true'}, True),
    ('/api/tudelu/extractions', {}, False),
    ('/api/tudelu/extractions', {'vision_enabled': 'true'}, True),
    ('/api/vectrim/extractions', {}, True),
    ('/api/vectrim/extractions', {'vision_enabled': 'false'}, False),
    ('/api/gpt/extractions', {}, False),
    ('/api/gpt/extractions', {'vision_enabled': 'true'}, False),
])
def test_upload_origin_defaults_and_explicit_vision_selection(workspace, monkeypatch, endpoint, fields, expected):
    module, files = workspace
    import canopy.vision as vision
    catalog_calls = []

    async def catalog():
        catalog_calls.append(True)
        return {'checkpoints': []}

    monkeypatch.setattr(vision, 'model_catalog', catalog)
    fields = dict(fields, auto_analyze='false', browser_audit_on_upload='false')
    with TestClient(module.app) as client:
        response = client.post(endpoint, files=files, data=fields, headers={'Authorization': 'Bearer test-token'})
        assert response.status_code == 201, response.text
        project = module.ledger.projects()[0]
        assert project['vision_options']['enabled'] is expected
        assert catalog_calls == ([True] if expected else [])
        assert project['status'] == 'ready' and not module.jobs


def test_explicit_atlas_vision_runs_before_automatic_takeoff(workspace, monkeypatch):
    module, files = workspace
    import canopy.pipeline as pipeline
    import canopy.vision as vision
    calls = []
    started = threading.Event()

    async def catalog():
        return {'checkpoints': [{'key': 'chosen.pt'}]}

    async def detect(db, pid, stage):
        calls.append(('vision', db.project(pid)['vision_options']['model_ref']))

    async def takeoff(self):
        calls.append(('takeoff', self.pid))
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(vision, 'model_catalog', catalog)
    monkeypatch.setattr(pipeline, 'run_vision', detect)
    monkeypatch.setattr(pipeline.Pipeline, 'takeoff', takeoff)
    with TestClient(module.app) as client:
        response = client.post('/api/projects', files=files, data={'vision_enabled': 'true', 'model_ref': 'chosen.pt'})
        assert response.status_code == 201, response.text
        pid = response.json()['id']
        assert started.wait(5)
        assert calls == [('vision', 'chosen.pt'), ('takeoff', pid)]
        client.post(f'/api/projects/{pid}/cancel')


def test_failed_remote_index_never_starts_takeoff(workspace, monkeypatch):
    module, files = workspace
    monkeypatch.setattr(module, 'remote_mode', lambda: True)

    original = module.run_pdf

    async def fail(function, *args, **kwargs):
        if function is module.index_pdf:
            raise ValueError('Unreadable PDF')
        return await original(function, *args, **kwargs)

    monkeypatch.setattr(module, 'run_pdf', fail)
    with TestClient(module.app) as client:
        response = client.post('/api/projects', files=files, headers={'Authorization': 'Bearer test-token'})
        assert response.status_code == 201
        pid = response.json()['id']

        async def finish():
            await module.jobs[pid]

        client.portal.call(finish)
        project = module.ledger.project(pid)
        assert project['status'] == 'failed' and 'run_id' not in project
        assert not project['analysis_queued']


@pytest.mark.parametrize('endpoint', ['/api/projects?reuse=true', '/api/tudelu/extractions', '/api/gpt/extractions'])
@pytest.mark.parametrize('status', ['failed', 'interrupted', 'complete', 'partial', 'cancelled'])
def test_reupload_retries_failed_saved_run_without_restarting_finished_work(workspace, monkeypatch, endpoint, status):
    module, files = workspace
    import canopy.pipeline as pipeline
    entered = threading.Event()

    async def takeoff(self):
        entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(pipeline.Pipeline, 'takeoff', takeoff)
    headers = {'Authorization': 'Bearer test-token'}
    opt_out = {'auto_analyze': 'false', 'browser_audit_on_upload': 'false'}
    with TestClient(module.app) as client:
        response = client.post(endpoint, files=files, data=opt_out, headers=headers)
        assert response.status_code == 201, response.text
        pid = module.ledger.projects()[0]['id']
        module.ledger.update(pid, status=status, run_id='previous-run')
        assert client.post(endpoint, files=files, data=opt_out, headers=headers).status_code == 201
        assert module.ledger.project(pid)['status'] == status and not entered.is_set()
        response = client.post(endpoint, files=files, headers=headers)
        assert response.status_code == 201, response.text
        assert len(module.ledger.projects()) == 1
        if status in ('failed', 'interrupted'):
            assert entered.wait(5)
            assert module.ledger.project(pid)['status'] == 'running'
            assert client.post(endpoint, files=files, headers=headers).status_code == 201
            client.post(f'/api/projects/{pid}/cancel', headers=headers)
        else:
            assert module.ledger.project(pid)['status'] == status and not entered.is_set()
