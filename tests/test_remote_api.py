import asyncio
import importlib
import time
from fastapi.testclient import TestClient
from canopy.db import Ledger
from scripts.create_demo import create


def configure(tmp_path, monkeypatch):
    app=importlib.import_module('canopy.app')
    monkeypatch.setattr(app,'ledger',Ledger(tmp_path/'ledger'))
    monkeypatch.setattr(app,'jobs',{})
    for key,value in dict(CANOPY_REMOTE='1',CANOPY_BUILDER_TOKEN='builder-test',CANOPY_VECTRIM_CLIENT_TOKEN='vectrim-test',
        CANOPY_WEB_PASSWORD='browser-password',CANOPY_SESSION_SECRET='session-signing-test',CANOPY_PUBLIC_URL='https://testserver').items():
        monkeypatch.setenv(key,value)
    monkeypatch.delenv('CANOPY_ORIGIN_SECRET',raising=False)
    return app


def test_remote_password_and_service_boundaries(tmp_path,monkeypatch):
    module=configure(tmp_path,monkeypatch)
    with TestClient(module.app,base_url='https://testserver') as client:
        assert client.get('/api/projects').status_code==401
        assert client.get('/api/health').json()['application']=='canopy-atlas'
        assert client.get('/api/session').json()==dict(remote=True,authenticated=False)
        assert client.post('/api/login',json={'password':'incorrect'}).status_code==401
        response=client.post('/api/login',json={'password':'browser-password'})
        assert response.status_code==200
        assert 'HttpOnly' in response.headers['set-cookie'] and 'Secure' in response.headers['set-cookie']
        assert client.get('/api/projects').status_code==200
        assert client.post('/api/projects/x/analyze',headers={'Origin':'https://unrelated.example'}).status_code==403
        # Browser sessions cannot impersonate the VECTRIM service at its YOLO endpoint.
        assert client.get('/api/yolo/model-weights').status_code==401
        client.post('/api/logout');assert client.get('/api/projects').status_code==401
        assert client.get('/api/projects',headers={'Authorization':'Bearer builder-test'}).status_code==200
        assert client.get('/api/projects',headers={'Authorization':'Bearer vectrim-test'}).status_code==200


def test_http_origin_redirects_to_secure_app(tmp_path,monkeypatch):
    module=configure(tmp_path,monkeypatch)
    monkeypatch.setenv('CANOPY_ORIGIN_SECRET','edge-test')
    with TestClient(module.app,base_url='http://testserver') as client:
        assert client.get('/health').status_code==200
        response=client.get('/?project=abc',follow_redirects=False)
        assert response.status_code==307 and response.headers['location']=='https://testserver/?project=abc'
        assert client.get('/api/session',headers={'x-atlas-origin':'edge-test'}).status_code==200


def test_gpt_upload_never_starts_yolo_and_indexes_asynchronously(tmp_path,monkeypatch):
    module=configure(tmp_path,monkeypatch)
    selected=[]
    async def options(enabled,model_ref): selected.append(enabled);return {'enabled':enabled}
    monkeypatch.setattr(module,'upload_options',options)
    original=module.run_pdf
    async def slow_process(function,*args,**kwargs):
        if function is module.index_pdf: await asyncio.sleep(.1)
        return await original(function,*args,**kwargs)
    monkeypatch.setattr(module,'run_pdf',slow_process)
    calls=[]
    class Pipeline:
        def __init__(self,db,pid): self.db,self.pid=db,pid
        async def run(self):
            calls.append(self.pid)
            self.db.update(self.pid,status='failed')  # no paid completion in the fixture
    monkeypatch.setattr(module,'Pipeline',Pipeline)
    with TestClient(module.app,base_url='https://testserver') as client:
        response=client.post('/api/gpt/extractions',headers={'Authorization':'Bearer vectrim-test'},
            data={'vision_enabled':'true'},files={'file':('test.pdf',create(tmp_path/'test.pdf').read_bytes(),'application/pdf')})
        assert response.status_code==201,response.text
        pid=response.json()['extraction_id']
        assert selected==[False]
        for _ in range(100):
            if calls: break
            time.sleep(.01)
        assert calls==[pid] and len(module.ledger.rows('pages',pid))==3


def test_yolo_proxy_preserves_request_and_does_not_forward_api_credentials(tmp_path,monkeypatch):
    module=configure(tmp_path,monkeypatch)
    import canopy.yolo_api as yolo
    monkeypatch.setenv('CANOPY_YOLO_API_URL','https://vision.example/canopy-api')
    requests=[]
    class Reply:
        status_code=200;is_redirect=False;headers={'content-type':'application/json'}
        async def aiter_bytes(self): yield b'{"status":"queued","job_id":"test"}'
        async def aclose(self): pass
    class Client:
        def __init__(self,**kw): pass
        def build_request(self,method,url,**kw):requests.append((method,url,kw));return kw
        async def send(self,request,**kw):
            requests[-1][2]['bytes']=b''.join([chunk async for chunk in request['content']])
            return Reply()
        async def aclose(self):pass
    monkeypatch.setattr(yolo.httpx,'AsyncClient',Client)
    with TestClient(module.app,base_url='https://testserver') as client:
        headers={'Authorization':'Bearer vectrim-test','Content-Type':'application/octet-stream'}
        response=client.post('/api/yolo/documents?model_ref=selected',headers=headers,content=b'original-pdf')
        assert response.status_code==200,response.text
        assert requests[0][1]=='https://vision.example/canopy-api/documents'
        assert requests[0][2]['bytes']==b'original-pdf'
        assert 'Authorization' not in requests[0][2]['headers']
        assert requests[0][2]['params']==[('model_ref','selected')]
        assert client.post('/api/yolo/model-weights/select',headers=headers).status_code==404
        assert not module.ledger.projects()


def test_yolo_compressed_catalog_is_readable_json(tmp_path,monkeypatch):
    import gzip
    import httpx
    import canopy.yolo_api as yolo
    module=configure(tmp_path,monkeypatch)
    monkeypatch.setenv('CANOPY_YOLO_API_URL','https://vision.example')
    monkeypatch.setenv('CANOPY_YOLO_API_TOKEN','upstream-only')
    original=httpx.AsyncClient
    def respond(request):
        assert request.headers['authorization']=='Bearer upstream-only'
        return httpx.Response(200,headers={'content-type':'application/json','content-encoding':'gzip'},
            content=gzip.compress(b'{"checkpoints":[{"key":"model-a"}]}'))
    monkeypatch.setattr(yolo.httpx,'AsyncClient',lambda **kwargs:original(transport=httpx.MockTransport(respond),**kwargs))
    with TestClient(module.app,base_url='https://testserver') as client:
        response=client.get('/api/yolo/model-weights',headers={'Authorization':'Bearer vectrim-test'})
        assert response.status_code==200
        assert response.json()=={'checkpoints':[{'key':'model-a'}]}
        assert 'content-encoding' not in response.headers
