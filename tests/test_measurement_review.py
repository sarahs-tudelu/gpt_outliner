import copy
import json
import pytest
from fastapi import HTTPException
from canopy.db import Ledger
from canopy.measurement_confirmation import confirmation_state, save_confirmation
from canopy.measurement_review import measurement_review_answer
from canopy.tudelu_presenter import snapshot


def fixture(tmp_path):
    db = Ledger(tmp_path)
    pid = db.create('test.pdf', 'test')['id']
    db.update(pid, run_id='r1', status='partial', stage='Review ready with exceptions')
    m = dict(status='measured', value_mm=304.8, value_ft=1, page=1, sheet_code='A101', basis='Printed source', method='printed', start=None, end=None)
    system = dict(id='C-01', name='Entry', canopy_type='suspended', location='Entry', orientation='north',
                  run_id='r1', status='confirmed', review_status='needs_review',
                  dimensions={axis: dict(m, kind=axis) for axis in ('width', 'fascia', 'projection')},
                  occurrences=[dict(page=1, sheet_code='A101', kind='plan')], issues=['Coordinate final attachment offset.'])
    db.put('systems', pid, system['id'], system)
    return db, pid, system


def test_confirmation_preserves_conflicts_and_expires_when_evidence_changes(tmp_path):
    db, pid, system = fixture(tmp_path)
    body = dict(action='confirm', evidence_key=confirmation_state(system)['evidence_key'], acknowledged_issues=True)
    assert save_confirmation(db, pid, system['id'], body)['accepted']
    saved = db.rows('systems', pid)[0]
    assert saved['issues'] == system['issues'] and saved['review_status'] == 'needs_review'
    state = snapshot(db, pid)
    row = state['measured_canopies'][0]
    assert row['render_ready'] and row['audit_review']['status'] == 'user_confirmed'
    assert state['browser_audit']['summary']['verified'] == 0
    assert state['browser_audit']['summary']['user_confirmed'] == 1
    assert state['browser_audit']['summary']['render_ready'] == 1
    saved['dimensions']['width']['value_mm'] = 609.6
    db.put('systems', pid, saved['id'], saved)
    assert not snapshot(db, pid)['measured_canopies'][0]['render_ready']
    with pytest.raises(HTTPException) as error:
        save_confirmation(db, pid, saved['id'], body)
    assert error.value.status_code == 409


@pytest.mark.parametrize('change', ['missing', 'variable', 'identity', 'running', 'unacknowledged', 'foreign-run'])
def test_incomplete_or_unreviewed_values_cannot_be_accepted(tmp_path, change):
    db, pid, system = fixture(tmp_path)
    if change in ('missing', 'variable'): system['dimensions']['projection'] = None
    if change == 'identity': system['status'] = 'uncertain'
    if change == 'running': db.update(pid, status='running')
    if change == 'foreign-run': system['run_id'] = 'old'
    db.put('systems', pid, system['id'], system)
    with pytest.raises(HTTPException):
        save_confirmation(db, pid, system['id'], dict(action='confirm', evidence_key=confirmation_state(system)['evidence_key'], acknowledged_issues=change != 'unacknowledged'))
    assert 'user_confirmation' not in db.rows('systems', pid)[0]


def test_confirmation_is_reversible_and_review_request_does_not_approve(tmp_path):
    db, pid, system = fixture(tmp_path)
    state = snapshot(db, pid)
    before = copy.deepcopy(db.rows('systems', pid))
    answer = measurement_review_answer([state])
    assert '0 of 1 systems are ready' in answer['answer'] and 'unresolved source evidence' in answer['answer']
    assert answer['selected_canopies'][0]['issues'] == system['issues']
    assert db.rows('systems', pid) == before
    body = dict(action='confirm', evidence_key=confirmation_state(system)['evidence_key'], acknowledged_issues=True)
    save_confirmation(db, pid, system['id'], body)
    assert not save_confirmation(db, pid, system['id'], dict(body, action='revoke'))['accepted']


def test_confirmation_http_round_trip_updates_drawings_and_can_be_revoked(tmp_path, monkeypatch):
    import importlib
    from fastapi.testclient import TestClient
    module = importlib.import_module('canopy.app')
    db, pid, system = fixture(tmp_path)
    monkeypatch.setattr(module, 'ledger', db)
    with TestClient(module.app) as client:
        url = f'/api/projects/{pid}/systems/{system["id"]}/confirmation'
        body = dict(action='confirm', evidence_key=confirmation_state(system)['evidence_key'])
        assert client.post(url, json=body).status_code == 400
        response = client.post(url, json=dict(body, acknowledged_issues=True))
        assert response.status_code == 200 and response.json()['accepted']
        row = snapshot(db, pid)['measured_canopies'][0]
        assert row['render_ready'] and row['audit_review']['status'] == 'user_confirmed'
        assert row['issues'] == system['issues']
        response = client.post(url, json=dict(body, action='revoke'))
        assert response.status_code == 200 and not response.json()['accepted']
        assert not snapshot(db, pid)['measured_canopies'][0]['render_ready']
