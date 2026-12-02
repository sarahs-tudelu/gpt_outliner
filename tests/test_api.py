import asyncio
import importlib
from fastapi.testclient import TestClient
from canopy.db import Ledger
from scripts.create_demo import create


def test_upload_review_export_and_origin_boundary(tmp_path,monkeypatch):
    module=importlib.import_module('canopy.app')
    monkeypatch.setattr(module,'ledger',Ledger(tmp_path/'data'))
    path=create(tmp_path/'input.pdf')
    with TestClient(module.app) as client:
        assert client.get('/api/health').status_code==200
        assert client.post('/api/connection-check',headers={'origin':'https://unrelated.example'}).status_code==403
        assert client.post('/api/projects',data={'vision_enabled':'false'},files={'file':('bad.pdf',b'not pdf')}).status_code==400
        response=client.post('/api/projects',data={'auto_analyze':'false'},files={'file':('input.pdf',path.read_bytes(),'application/pdf')})
        assert response.status_code==201
        pid=response.json()['id']
        data=client.get('/api/projects/'+pid).json()
        assert len(data['pages'])==3 and data['project']['status']=='ready'
        assert 'text' not in data['pages'][0]
        assert client.get(f'/api/projects/{pid}/pages/1/image').headers['content-type']=='image/png'
        assert client.get(f'/api/projects/{pid}/pages/99/image').status_code==404
        assert 'NORTH ELEVATION' in client.get(f'/api/projects/{pid}/pages/1/text').json()['text']
        assert client.get(f'/api/projects/{pid}/export.json').json()['schema_version']==1
        assert client.get(f'/api/projects/{pid}/export.csv').status_code==200
        assert client.get(f'/api/projects/{pid}/annotated.pdf').content.startswith(b'%PDF')
        assert client.get('/api/projects/missing').status_code==404
        config=client.get('/api/config')
        assert 'OPENAI_API_KEY' not in config.text
        assert config.json()['max_upload_mb'] is None and config.json()['max_pages'] is None
        assert config.json()['names']['takeoff'] and config.json()['takeoff_model']


def test_analyze_runs_one_job_per_set_and_can_be_cancelled(tmp_path,monkeypatch):
    module=importlib.import_module('canopy.app')
    ledger=Ledger(tmp_path/'data')
    monkeypatch.setattr(module,'ledger',ledger)
    class Job:
        def __init__(self,db,pid):self.db,self.pid=db,pid
        async def run(self):
            try:await asyncio.sleep(30)
            except asyncio.CancelledError:
                self.db.update(self.pid,status='cancelled');raise
    monkeypatch.setattr(module,'Pipeline',Job)
    monkeypatch.setattr(module,'jobs',{})  # tasks belong to this client's event loop
    with TestClient(module.app) as client:
        pid=client.post('/api/projects',data={'auto_analyze':'false'},files={'file':('input.pdf',create(tmp_path/'input.pdf').read_bytes(),'application/pdf')}).json()['id']
        # Older clients sent page-worker options; they are ignored.
        assert client.post(f'/api/projects/{pid}/analyze',json={'concurrency':4,'visual_sweep':True}).status_code==202
        assert client.post(f'/api/projects/{pid}/analyze').status_code==409
        assert client.post(f'/api/projects/{pid}/cancel').json()['status']=='cancelled'


def test_annotated_pdf_marks_take_off_values_that_cite_text_instead_of_endpoints(tmp_path,monkeypatch):
    import fitz
    module=importlib.import_module('canopy.app')
    ledger=Ledger(tmp_path/'data')
    monkeypatch.setattr(module,'ledger',ledger)
    with TestClient(module.app) as client:
        pid=client.post('/api/projects',data={'auto_analyze':'false'},files={'file':('input.pdf',create(tmp_path/'input.pdf').read_bytes(),'application/pdf')}).json()['id']
        ledger.update(pid,run_id='run')
        box=dict(x0=.3,y0=.42,x1=.33,y1=.424)
        printed=dict(kind='width',page=1,start=None,end=None,citation=dict(page=1,text='20\'-0"',box=box),value_mm=6096,status='measured',
                     method='printed',basis='Dimension string above the canopy')
        scaled=dict(printed,kind='projection',start=dict(x=.2,y=.5),end=dict(x=.2,y=.6),citation=dict(page=1,text='10\'-0"',box=box),method='scaled')
        ledger.put('systems',pid,'C-01',dict(id='C-01',run_id='run',name='Entry canopy',review_status='ready',
            outlines=[dict(page=1,approximate=True,points=[dict(x=.2,y=.3),dict(x=.6,y=.3),dict(x=.6,y=.5),dict(x=.2,y=.5)])],
            measurements=[printed,scaled]))
        response=client.get(f'/api/projects/{pid}/annotated.pdf')
        assert response.status_code==200
        with fitz.open(stream=response.content,filetype='pdf') as doc:
            kinds=sorted(a.type[1] for a in doc[0].annots())
        assert kinds==['Line','Polygon','Square']
