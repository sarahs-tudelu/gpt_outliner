import asyncio
import importlib
import os
import time

import pytest
from fastapi.testclient import TestClient

from canopy.db import Ledger
from canopy.pdf import index_pdf, pdf_metadata, render
from canopy.pdf_worker import run_pdf
from scripts.create_demo import create


def test_pdf_work_is_in_another_process_and_progress_retains_page_order(tmp_path):
    source=create(tmp_path/'source.pdf')
    events=[]
    async def scenario():
        assert await run_pdf(os.getpid)!=os.getpid()
        pages=await run_pdf(pdf_metadata,source)
        assert len(pages)==3 and all(p['index_status']=='pending' for p in pages)
        indexed=await run_pdf(index_pdf,source,progress=events.append)
        assert indexed==index_pdf(source)
        assert (await run_pdf(render,source,2,400)).startswith(b'\x89PNG')
    asyncio.run(scenario())
    assert [e['page'] for e in events if e['kind']=='indexing']==[1,2,3]
    assert [e['page']['number'] for e in events if e['kind']=='page']==[1,2,3]


def test_cancelling_pdf_work_terminates_the_child_and_releases_capacity(monkeypatch):
    import canopy.pdf_worker as worker
    processes=[]
    original=asyncio.create_subprocess_exec
    async def spawn(*args,**kwargs):
        process=await original(*args,**kwargs)
        processes.append(process)
        return process
    monkeypatch.setattr(asyncio,'create_subprocess_exec',spawn)
    async def scenario():
        task=asyncio.create_task(worker.run_pdf(time.sleep,60))
        while not processes: await asyncio.sleep(.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError): await task
        assert processes[0].returncode is not None
        assert await worker.run_pdf(os.getpid)!=os.getpid()
    asyncio.run(scenario())


def test_timeout_stops_pdf_work():
    async def scenario():
        with pytest.raises(TimeoutError): await run_pdf(time.sleep,60,timeout=.3)
        assert await run_pdf(os.getpid)!=os.getpid()
    asyncio.run(scenario())


def test_http_and_sheet_previews_work_during_indexing_and_partial_retry(tmp_path,monkeypatch):
    module=importlib.import_module('canopy.app')
    monkeypatch.setattr(module,'ledger',Ledger(tmp_path/'data'))
    monkeypatch.setattr(module,'jobs',{})
    monkeypatch.setattr(module,'remote_mode',lambda:True)
    monkeypatch.setenv('CANOPY_BUILDER_TOKEN','test-token')
    original=module.run_pdf
    entered=[]
    async def slow_index(function,*args,**kwargs):
        if function is module.index_pdf:
            entered.append(True)
            kwargs['progress']({'kind':'page','page':index_pdf(args[0])[0],'total':3})
            # A real child process occupies the indexing wait while HTTP keeps serving.
            return await original(time.sleep,60)
        return await original(function,*args,**kwargs)
    monkeypatch.setattr(module,'run_pdf',slow_index)
    source=create(tmp_path/'source.pdf')
    headers={'Authorization':'Bearer test-token'}
    with TestClient(module.app) as client:
        response=client.post('/api/projects',headers=headers,files={'file':('source.pdf',source.read_bytes(),'application/pdf')})
        assert response.status_code==201,response.text
        pid=response.json()['id']
        for _ in range(100):
            if entered: break
            time.sleep(.01)
        started=time.monotonic()
        assert client.get('/api/health').status_code==200
        detail=client.get('/api/projects/'+pid,headers=headers).json()
        assert len(detail['pages'])==3 and detail['project']['indexed_pages']==1
        assert detail['pages'][1]['index_status']=='pending'
        assert time.monotonic()-started<1
        image=client.get(f'/api/projects/{pid}/pages/2/image',headers=headers)
        assert image.status_code==200 and image.content.startswith(b'\x89PNG')
        assert client.post(f'/api/projects/{pid}/cancel',headers=headers).json()['status']=='cancelled'
        monkeypatch.setattr(module,'run_pdf',original)
        calls=[]
        class Pipeline:
            def __init__(self,db,pid):self.db,self.pid=db,pid
            async def run(self):
                calls.append(self.pid)
                self.db.update(self.pid,status='failed')  # no paid inference in the test
        monkeypatch.setattr(module,'Pipeline',Pipeline)
        assert client.post(f'/api/projects/{pid}/analyze',headers=headers).status_code==202
        async def finish():await module.jobs[pid]
        client.portal.call(finish)
        assert calls==[pid]
        assert module.ledger.project(pid)['index_complete']
        assert all(p['index_status']=='complete' for p in module.ledger.rows('pages',pid))
