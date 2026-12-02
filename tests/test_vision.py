import asyncio
import importlib
import json
from pathlib import Path

import fitz
import httpx
import pytest
from fastapi.testclient import TestClient

from canopy.agents import AgentError
from canopy.db import Ledger
from canopy.vision import VisionClient, candidate_rows, evidence_context, run_vision

EID = 'a'*32
MODEL = 'training/elevation.pt'


@pytest.fixture
def project(tmp_path):
    db = Ledger(tmp_path)
    pid = db.create('test.pdf', 'digest')['id']
    (tmp_path/pid).mkdir()
    with fitz.open() as doc:
        doc.new_page(width=600, height=800)
        doc.save(tmp_path/pid/'source.pdf')
    db.put('pages', pid, 1, dict(number=1, width_pt=600, height_pt=800))
    db.update(pid, vision_options=dict(enabled=True, model_ref=MODEL))
    return db, pid


class Remote:
    def __init__(self, *, failed=False, legacy=False, wrong_model=False):
        self.calls=[]; self.failed=failed; self.legacy=legacy; self.wrong_model=wrong_model
    async def __aenter__(self): return self
    async def __aexit__(self,*args): pass
    async def request(self, method, path, **kwargs):
        self.calls.append((method,path,kwargs))
        if method=='POST': return dict(extraction_id=EID,browser_audit_scheduled=self.legacy)
        if path==f'extractions/{EID}':
            return dict(status='succeeded',outliner_status='failed' if self.failed else 'succeeded',
                canopy_model_requested='different' if self.wrong_model else MODEL,
                labeled_canopy_files=[dict(page_number=1,page_complete=True,geojson_url=f'/api/vectrim/extractions/{EID}/labeled-files/p.geojson')])
        return dict(features=[dict(id='raw-1', geometry=dict(type='Polygon',coordinates=[[[60,80],[300,80],[300,240],[60,240]]]),
            properties=dict(vision_class='canopy-deck', confidence=.9))])


def test_vision_only_receipt_is_reused_and_evidence_is_in_original_coordinates(project):
    db,pid=project; remote=Remote()
    async def work():
        await run_vision(db,pid,lambda *a,**k:None,client_factory=lambda:remote)
        await run_vision(db,pid,lambda *a,**k:None,client_factory=lambda:remote)
    asyncio.run(work())
    posts=[c for c in remote.calls if c[0]=='POST']
    assert len(posts)==1
    assert posts[0][2]['data']['browser_audit_on_upload']=='false'
    assert posts[0][2]['data']['model_ref']==MODEL
    assert not any('browser-audit' in c[1] or 'questions' in c[1] for c in remote.calls)
    vision=db.project(pid)['vision']
    assert vision['status']=='complete'
    assert vision['pages'][0]['candidates'][0]['box']==[.1,.1,.5,.3]
    assert 'untrusted predictions' in evidence_context(db,pid)
    assert (db.root/pid/'vision/page-1.json').exists()


@pytest.mark.parametrize('options',[dict(failed=True),dict(legacy=True),dict(wrong_model=True)])
def test_failed_or_unconfirmed_vision_never_produces_completed_evidence(project,options):
    db,pid=project;remote=Remote(**options)
    with pytest.raises(AgentError): asyncio.run(run_vision(db,pid,lambda *a,**k:None,client_factory=lambda:remote))
    assert db.project(pid)['vision']['status']=='failed'
    assert evidence_context(db,pid)==''
    assert db.project(pid)['vision']['extraction_id']==EID


def test_artifact_cannot_forward_service_token_to_another_host(monkeypatch):
    monkeypatch.setenv('VECTRIM_API_BASE_URL','https://vectrim.example/api/vectrim')
    monkeypatch.setenv('VECTRIM_SERVICE_TOKEN','test-token')
    async def work():
        async with VisionClient() as client:
            with pytest.raises(AgentError): await client.request('GET','//untrusted.example/artifact')
    asyncio.run(work())


def test_builder_and_vectrim_audit_share_the_same_atlas_job_and_upload_selection(tmp_path,monkeypatch):
    module=importlib.import_module('canopy.app')
    db=Ledger(tmp_path/'data');monkeypatch.setattr(module,'ledger',db);monkeypatch.setattr(module,'jobs',{})
    monkeypatch.setenv('CANOPY_BUILDER_TOKEN','test-token')
    async def options(enabled,model_ref): return dict(enabled=enabled,model_ref=model_ref)
    monkeypatch.setattr(module,'upload_options',options)
    calls=[]
    class Pipeline:
        def __init__(self,db,pid): self.db,self.pid=db,pid
        async def run(self):
            calls.append(self.pid)
            await asyncio.sleep(.15)
            self.db.update(self.pid,status='failed')  # stub ends without invoking a paid completion call
    monkeypatch.setattr(module,'Pipeline',Pipeline)
    with fitz.open() as doc:
        doc.new_page(); pdf=doc.tobytes()
    headers={'Authorization':'Bearer test-token'}
    with TestClient(module.app) as client:
        def upload(model): return client.post('/api/tudelu/extractions',headers=headers,
            data=dict(model_ref=model,vision_enabled='true',browser_audit_on_upload='false'),files={'file':('drawing.pdf',pdf,'application/pdf')})
        first=upload(MODEL); assert first.status_code==201,first.text
        pid=first.json()['extraction_id']
        assert upload(MODEL).json()['extraction_id']==pid
        assert upload('second.pt').json()['extraction_id']!=pid
        assert client.post(f'/api/vectrim/extractions/{pid}/browser-audit').status_code==401
        assert client.post(f'/api/vectrim/extractions/{pid}/browser-audit',headers=headers).status_code==202
        assert client.post(f'/api/tudelu/extractions/{pid}/browser-audit',headers=headers).status_code==202
        assert calls==[pid]
        assert db.project(pid)['vision_options']['model_ref']==MODEL


def test_pipeline_runs_vision_before_atlas_and_blocks_when_vision_fails(project,monkeypatch):
    import canopy.pipeline as module
    db,pid=project;events=[]
    class Agents:
        async def close(self): pass
    async def vision(*a): events.append('vision')
    async def takeoff(self): events.append('atlas')
    monkeypatch.setattr(module,'run_vision',vision);monkeypatch.setattr(module.Pipeline,'takeoff',takeoff)
    asyncio.run(module.Pipeline(db,pid,Agents()).run()); assert events==['vision','atlas']
    events.clear()
    async def fail(*a): raise AgentError('Vision failed')
    monkeypatch.setattr(module,'run_vision',fail)
    asyncio.run(module.Pipeline(db,pid,Agents()).run())
    assert not events and db.project(pid)['status']=='failed'
