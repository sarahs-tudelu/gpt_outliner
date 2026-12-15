import importlib
import json
import fitz
from fastapi.testclient import TestClient
from canopy.db import Ledger
from canopy.tudelu_presenter import canopy_record
import pytest


def test_builder_requires_service_auth_and_reuses_saved_source(tmp_path, monkeypatch):
    module=importlib.import_module('canopy.app')
    monkeypatch.setattr(module,'ledger',Ledger(tmp_path/'data'))
    monkeypatch.setenv('CANOPY_BUILDER_TOKEN','test-service-token')
    headers={'Authorization':'Bearer test-service-token'}
    with fitz.open() as doc:
        p=doc.new_page();p.insert_text((30,60),'CANOPY ATLAS ARCHITECTURAL DRAWING A101')
        pdf=doc.tobytes()
    with TestClient(module.app) as client:
        assert client.get('/api/tudelu/auth/automation-session').status_code==401
        assert client.get('/api/tudelu/auth/automation-session',headers=headers).json()['provider']=='canopy-atlas'
        def upload():
            return client.post('/api/tudelu/extractions',headers=headers,
                data={'browser_audit_on_upload':'false','vision_enabled':'false'},files={'file':('plan.pdf',pdf,'application/pdf')})
        r=upload();assert r.status_code==201
        pid=r.json()['extraction_id']
        assert upload().json()['extraction_id']==pid
        assert len(module.ledger.projects())==1
        module.ledger.update(pid,status='partial',run_id='saved-run',stage='Review ready with exceptions')
        response=client.post('/api/tudelu/questions/stream',headers=headers,
            json={'extraction_ids':[pid],'question':'Audit the canopies','browser_control':'force'})
        events=[json.loads(line) for line in response.text.splitlines()]
        assert events[-1]['type']=='result'
        assert 'exceptions' in events[-1]['answer']['answer']
        assert module.ledger.project(pid)['run_id']=='saved-run'
        assert client.get(f'/api/tudelu/extractions/{pid}/page-image/1',headers=headers).headers['content-type']=='image/png'


def test_measurement_flags_survive_builder_conversion():
    system=dict(id='C-02',name='Post canopy',canopy_type='post_supported',location='entry',orientation='east',
                review_status='needs_review',dimensions={},issues=['Variable projection'],
                occurrences=[dict(page=4,kind='elevation',sheet_code='A-301')],aliases=['C-11'])
    row=canopy_record(system,'a'*32)
    assert row['id']=='C-02' and row['aliases']==['C-11']
    assert row['page_number']==4 and row['issues']==['Variable projection']
    assert row['render_ready'] is False and row['completed'] is False
    assert row['audit_review']['status']=='needs_review'
    assert row['scope']=='unknown'
    system['scope']='existing'
    assert canopy_record(system,'a'*32)['scope']=='existing'


def conversation_system(sid, product):
    width = dict(kind='width', method='printed', value_mm=5791.2, value_ft=19.0, page=2, sheet_code='A102', basis='Roof plan',
                 start=None, end=None, citation=dict(page=2, text='19\'-0"', box=dict(x0=.3, y0=.42, x1=.33, y1=.424)), scale=None)
    return dict(id=sid, name=f'{product} {sid}', product=product, canopy_type='other', location='South face', orientation='',
                review_status='ready', dimensions=dict(width=width, projection=None, fascia=None), issues=[],
                occurrences=[dict(page=2, kind='plan', sheet_code='A102')], outlines=[], measurements=[width], aliases=[])


def test_conversation_records_without_endpoints_reach_the_builder():
    record = canopy_record(conversation_system('C-01', 'canopy'), 'pid')
    width = record['dimensions']['width']
    assert width['line'] is None and width['source'] == 'printed' and width['citation']['text'] == '19\'-0"'
    assert width['feet'] == 19.0 and record['product'] == 'canopy'


def test_builder_receives_only_the_product_its_project_sells(tmp_path):
    from canopy.tudelu_presenter import snapshot
    db = Ledger(tmp_path/'data')
    pid = db.create('plans.pdf', 'digest')['id']
    db.update(pid, project_type='pergola', run_id='r1', status='complete', stage='Review ready')
    for s in (conversation_system('C-01', 'canopy'), conversation_system('C-02', 'pergola')):
        db.put('systems', pid, s['id'], dict(s, run_id='r1'))
    state = snapshot(db, pid)
    assert [r['id'] for r in state['measured_canopies']] == ['C-02']
    assert state['browser_audit']['summary']['other_products'] == {'canopy': 1}
    db.update(pid, project_type='canopy')
    assert [r['id'] for r in snapshot(db, pid)['measured_canopies']] == ['C-01']


def test_pergola_height_and_posts_reach_the_builder():
    system = conversation_system('C-03', 'pergola')
    height = dict(system['dimensions']['width'], kind='height', value_mm=3200.4, value_ft=10.5, method='levels')
    system.update(post_count=6, posts=dict(count=6, page=2, box=dict(x0=.2, y0=.3, x1=.6, y1=.5), basis='Six posts'))
    system['dimensions']['height'] = height
    record = canopy_record(system, 'pid')
    assert record['post_count'] == 6 and record['dimensions']['height']['feet'] == 10.5 and record['product'] == 'pergola'


@pytest.mark.parametrize('status,warning',[
    ('partial','Page 11: evidence analysis failed (OpenAI rate or quota limit reached.)'),
    ('failed','Conversation takeoff failed (OpenAI rate or quota limit reached.)'),
])
def test_failed_inspections_are_not_successful_empty_inventories(tmp_path,status,warning):
    from canopy.tudelu_presenter import snapshot, summary_answer
    db=Ledger(tmp_path)
    pid=db.create('drawing.pdf','hash')['id']
    db.update(pid,status=status,run_id='r',stage='Inspection finished with exceptions',warnings=[warning])
    state=snapshot(db,pid)
    assert state['browser_audit']['status']=='failed'
    assert not state['browser_audit']['finished']
    assert state['browser_audit']['summary']['coverage_incomplete']
    assert state['outliner_status']=='failed'
    assert 'not a verified canopy count' in summary_answer(state)['answer']
    db.update(pid,status='complete',warnings=[])
    assert snapshot(db,pid)['browser_audit']['complete']
