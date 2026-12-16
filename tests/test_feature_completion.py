import asyncio
from copy import deepcopy
import json
import pytest
from canopy.db import Ledger
from canopy.feature_completion import FeatureCompleter, completion_candidate, commit_candidate
from canopy.schemas import FeatureCompletion
from canopy.tudelu_presenter import snapshot
from test_takeoff import PAGES, PAGE, row_line, dim, cite


def fixture(tmp_path):
    db = Ledger(tmp_path)
    pid = db.create('source.pdf', 'test-source')['id']
    db.update(pid, status='partial', run_id='original-run', stage='Review needed')
    width = row_line('6\' - 4"', .880)
    fascia = next(l for l in PAGE['lines'] if l['text'] == '- 8" THICK CANOPY')
    canopy = dict(name='Entry canopy', product='canopy', canopy_type='hanger_rod', tag='C1-C',
        location='Entry', mounting='building-mounted', support='Hanger rods',
        views=[dict(page=30, kind='elevation', title='Entry', box=dict(x0=.2, y0=.3, x1=.4, y1=.4))],
        width=dim('6\'-4"', 'printed', cite('6\' - 4"', 30, width)),
        projection=dim('6\'-4"', 'printed', cite('6\' - 4"', 30, width)),
        fascia=dim('0\'-8"', 'printed', cite('8"', 30, fascia)), height=None, posts=None, spacing=None, notes='Confirmed entry')
    original = dict(id='C-17', name='Entry', product='canopy', run_id='original-run', status='confirmed',
        review_status='needs_review', issues=['Projection is unresolved'], dimensions={}, measurements=[],
        location='Entry', orientation='', canopy_type='hanger_rod', aliases=['entry-existing'],
        occurrences=[dict(page=30, sheet_code='A-301', kind='elevation', observation_id='existing-v', bounds=canopy['views'][0]['box'])],
        outlines=[dict(page=30, points=[dict(x=.2, y=.3)], observation_id='existing-v')])
    result = dict(system_id='C-17', identity_confirmed=True, identity_basis='The entry tag and location match.', canopy=canopy,
        issue_resolutions=[dict(index=0, disposition='resolved', reason='The source span is cited.', pages=[30])], remaining_blockers=[])
    for page in PAGES.values(): db.put('pages', pid, page['number'], dict(page, architectural=True, view_kinds=['elevation']))
    db.put('systems', pid, original['id'], original)
    return db, pid, original, result


def test_source_checked_completion_preserves_identity_and_enters_drawing_flow(tmp_path):
    db, pid, original, result = fixture(tmp_path)
    candidate = completion_candidate(original, result, PAGES)
    assert candidate['review_status'] == 'ready'
    assert candidate['id'] == 'C-17' and candidate['run_id'] == 'original-run'
    assert candidate['aliases'] == original['aliases'] and candidate['outlines'] == original['outlines']
    assert candidate['feature_review']['prior_issues'] == original['issues']
    assert 'user_confirmation' not in candidate
    assert commit_candidate(db, pid, original, candidate)
    row = snapshot(db, pid)['measured_canopies'][0]
    assert row['render_ready'] and row['audit_review']['status'] == 'verified'
    assert not row['measurement_review']['accepted']


@pytest.mark.parametrize('problem', ['missing', 'fabricated', 'unresolved-conflict', 'omitted-conflict', 'different-identity', 'bad-view', 'levels', 'irregular'])
def test_unresolved_or_uncheckable_features_remain_blocked(tmp_path, problem):
    db, pid, original, result = fixture(tmp_path)
    if problem == 'missing': result['canopy']['fascia'] = None
    if problem == 'fabricated': result['canopy']['fascia']['value'] = '0\'-11"'
    if problem == 'unresolved-conflict': result['issue_resolutions'][0]['disposition'] = 'unresolved'
    if problem == 'omitted-conflict': result['issue_resolutions'] = []
    if problem == 'different-identity': result['identity_confirmed'] = False
    if problem == 'bad-view': result['canopy']['views'][0]['page'] = 99
    if problem == 'levels': result['canopy']['fascia']['method'] = 'levels'
    if problem == 'irregular': result['remaining_blockers'] = ['Variable footprint needs segment drawings.']
    candidate = completion_candidate(original, result, PAGES)
    assert candidate['review_status'] == 'needs_review' and candidate['issues']


def test_commit_cannot_overwrite_newer_source_evidence(tmp_path):
    db, pid, original, result = fixture(tmp_path)
    candidate = completion_candidate(original, result, PAGES)
    newer = dict(original, issues=['A new source conflict'])
    db.put('systems', pid, original['id'], newer)
    assert not commit_candidate(db, pid, original, candidate)
    assert db.rows('systems', pid) == [newer]


def test_variable_projection_segments_cannot_be_replaced_with_a_rectangle(tmp_path):
    db, pid, original, result = fixture(tmp_path)
    original['measurements'] = [dict(kind='projection', axis_role='segment', segment=str(n), status='measured', value_mm=n) for n in (1000, 1400)]
    candidate = completion_candidate(original, result, PAGES)
    assert candidate['review_status'] == 'needs_review'
    assert candidate['dimensions']['projection'] is None
    assert candidate['measurements'][:2] == original['measurements']


def test_runner_uses_model_and_keeps_existing_roster(tmp_path, monkeypatch):
    import canopy.feature_completion as module
    db, pid, original, result = fixture(tmp_path)
    calls = []
    async def model(*args, **kwargs):
        calls.append(kwargs)
        return FeatureCompletion.model_validate(dict(systems=[result]))
    class Agents:
        async def close(self): pass
    monkeypatch.setattr(module, 'run_takeoff', model)
    asyncio.run(FeatureCompleter(db, pid, agents=Agents()).run())
    assert calls[0]['role'] == 'feature_completion'
    assert calls[0]['context']['saved_systems'][0]['id'] == original['id']
    assert db.project(pid)['status'] == 'complete'
    assert db.rows('systems', pid)[0]['id'] == original['id']
    assert list((tmp_path/pid).glob('feature-review-*.json'))


def test_model_failure_preserves_prior_measurements(tmp_path, monkeypatch):
    import canopy.feature_completion as module
    db, pid, original, result = fixture(tmp_path)
    async def model(*args, **kwargs): raise RuntimeError('failure')
    class Agents:
        async def close(self): pass
    monkeypatch.setattr(module, 'run_takeoff', model)
    asyncio.run(FeatureCompleter(db, pid, agents=Agents()).run())
    assert db.rows('systems', pid) == [original]
    assert db.project(pid)['feature_completion']['status'] == 'failed'


def test_confirm_message_runs_completion_and_streams_a_checked_result(tmp_path, monkeypatch):
    import importlib
    import canopy.feature_completion as completion
    from fastapi.testclient import TestClient
    app = importlib.import_module('canopy.app')
    db, pid, original, result = fixture(tmp_path)
    async def model(*args, **kwargs): return FeatureCompletion.model_validate(dict(systems=[result]))
    monkeypatch.setattr(completion, 'run_takeoff', model)
    monkeypatch.setattr(app, 'ledger', db)
    monkeypatch.setattr(app, 'jobs', {})
    monkeypatch.setenv('CANOPY_BUILDER_TOKEN', 'test-token')
    with TestClient(app.app) as client:
        response = client.post('/api/tudelu/questions/stream', headers={'Authorization': 'Bearer test-token'},
            json=dict(extraction_ids=[pid], question='confirm all measurements', review_measurements=True))
        events = [json.loads(line) for line in response.text.splitlines()]
        assert events[0]['type'] == 'status'
        assert events[-1]['type'] == 'result'
        assert events[-1]['answer']['selected_canopies'][0]['render_ready']
        assert '1 of 1 systems are ready' in events[-1]['answer']['answer']


def test_discovery_leaves_feature_completion_to_an_explicit_request(tmp_path, monkeypatch):
    import importlib
    from fastapi.testclient import TestClient
    app = importlib.import_module('canopy.app')
    db, pid, original, result = fixture(tmp_path)
    calls = []
    async def discovery(self): self.db.update(self.pid, status='partial')
    async def complete(self):
        calls.append(self.pid)
        self.db.update(self.pid, status='complete')
    monkeypatch.setattr(app, 'ledger', db)
    monkeypatch.setattr(app, 'jobs', {})
    monkeypatch.setattr(app.Pipeline, 'run', discovery)
    monkeypatch.setattr(app.FeatureCompleter, 'run', complete)
    with TestClient(app.app) as client:
        assert client.post(f'/api/projects/{pid}/analyze', json={}).status_code == 202
        client.get('/api/health')
    assert calls == []
    assert db.project(pid)['status'] == 'partial'


def test_credit_failure_streams_an_error_and_never_claims_confirmation(tmp_path, monkeypatch):
    import importlib
    import canopy.feature_completion as completion
    from canopy.agents import AgentError
    from fastapi.testclient import TestClient
    app = importlib.import_module('canopy.app')
    db, pid, original, result = fixture(tmp_path)
    async def model(*args, **kwargs): raise AgentError('OpenAI credits exhausted. Add credits, then resume.')
    monkeypatch.setattr(completion, 'run_takeoff', model)
    monkeypatch.setattr(app, 'ledger', db)
    monkeypatch.setattr(app, 'jobs', {})
    monkeypatch.setenv('CANOPY_BUILDER_TOKEN', 'test-token')
    with TestClient(app.app) as client:
        response = client.post('/api/tudelu/questions/stream', headers={'Authorization': 'Bearer test-token'},
            json=dict(extraction_ids=[pid], question='confirm all measurements', review_measurements=True))
        events = [json.loads(line) for line in response.text.splitlines()]
    assert events[-1]['type'] == 'error' and 'credits exhausted' in events[-1]['message']
    assert not any(e['type'] == 'result' for e in events)
    assert db.rows('systems', pid) == [original]
