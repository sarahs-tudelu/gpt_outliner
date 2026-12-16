import asyncio
from contextlib import asynccontextmanager
import csv
import hashlib
import io
import json
import logging
import os
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .agents import safe_error
from .config import credential_source, credentials, settings
from .db import Ledger
from .pdf import annotate_pdf, index_pdf, pdf_metadata, render
from .pdf_worker import run_pdf
from .pipeline import Pipeline, model_name
from .vision import model_catalog, upload_options
from .measurement_confirmation import confirmation_state, save_confirmation
from .feature_completion import FeatureCompleter
from .service_access import authorized, remote_mode, router as access_router
from .yolo_api import router as yolo_router
from .scaled_evidence import measurements_with_warnings, shared_span_warnings

ledger = Ledger(settings.data)
jobs = {}


@asynccontextmanager
async def lifespan(app):
    for p in ledger.projects():
        if p['status'] in ('running', 'indexing'):
            ledger.update(p['id'], status='interrupted', stage='Server restarted; retry to resume cached work')
    yield
    tasks = list(jobs.values())
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


app = FastAPI(title='Canopy Atlas', lifespan=lifespan)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=['*'] if remote_mode() else ['127.0.0.1', 'localhost', '[::1]', 'testserver'])


@app.middleware('http')
async def local_origin(request: Request, call_next):
    # The original HTTP load-balancer address redirects to the HTTPS front door.
    # Only CloudFront sends this private origin header; health checks stay public.
    if remote_mode() and request.url.path not in ('/health', '/api/health'):
        origin_key = os.getenv('CANOPY_ORIGIN_SECRET', '')
        import hmac
        if origin_key and not hmac.compare_digest(request.headers.get('x-atlas-origin', ''), origin_key):
            public = os.getenv('CANOPY_PUBLIC_URL', '').rstrip('/')
            if public:
                return RedirectResponse(public + request.url.path + ('?'+request.url.query if request.url.query else ''), status_code=307)
            return JSONResponse({'detail':'Use the secure Canopy Atlas address'}, status_code=403)
    origin = request.headers.get('origin')
    expected_origin = os.getenv('CANOPY_PUBLIC_URL') if remote_mode() else str(request.base_url)
    if origin and origin.rstrip('/') != (expected_origin or str(request.base_url)).rstrip('/'):
        return JSONResponse({'detail': 'Cross-origin access is disabled'}, status_code=403)
    if remote_mode() and request.url.path.startswith('/api/') and request.url.path not in (
            '/api/health', '/api/session', '/api/login') and not authorized(request):
        return JSONResponse({'detail':'Sign in to Canopy Atlas or use a service token'}, status_code=401)
    response = await call_next(request)
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['Referrer-Policy'] = 'no-referrer'
    response.headers['Content-Security-Policy'] = "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'; frame-ancestors 'none'; object-src 'none'"
    return response


def project_or_404(pid):
    project = ledger.project(pid)
    if not project:
        raise HTTPException(404, 'Project not found')
    return project


def current_rows(table, pid, project):
    return [r for r in ledger.rows(table, pid) if r.get('run_id') == project.get('run_id')]


def openai_models():
    """The configured OpenAI models; Claude models are served by Anthropic's API."""
    models = (settings.takeoff_model, settings.takeoff_review_model, settings.question_model)
    return list(dict.fromkeys(m for m in models if m and not m.startswith('claude-')))


@app.get('/api/config')
def config():
    return dict(takeoff_model=settings.takeoff_model, takeoff_effort=settings.takeoff_effort,
                takeoff_review_model=settings.takeoff_review_model or None, question_model=settings.question_model,
                names=dict(takeoff=model_name(settings.takeoff_model),
                           review=model_name(settings.takeoff_review_model) if settings.takeoff_review_model else None),
                credential_source=credential_source(), max_upload_mb=None, max_pages=None)


@app.get('/api/health')
@app.get('/health')
def health():
    return dict(status='ok', active_jobs=sum(not t.done() for t in jobs.values()), workflow='conversation-takeoff-3',
                application='canopy-atlas', release=os.getenv('CANOPY_RELEASE', 'local'), api_version='1')


@app.post('/api/connection-check')
async def connection_check():
    from openai import AsyncOpenAI
    try:
        key, source = await asyncio.to_thread(credentials)
        async with AsyncOpenAI(api_key=key, timeout=30, max_retries=0) as client:
            models = await client.models.list()
            names = {m.id for m in models.data}
        models = openai_models()
        return dict(ok=all(m in names for m in models), source=source, models={m: m in names for m in models})
    except Exception as exc:
        return JSONResponse(dict(ok=False, error=safe_error(exc)), status_code=400)


@app.get('/api/projects')
def projects():
    return ledger.projects()


@app.get('/api/vision/models')
async def vision_models():
    try:
        return await model_catalog()
    except Exception as exc:
        raise HTTPException(503, safe_error(exc)) from None


@app.post('/api/projects', status_code=201)
async def upload(file: UploadFile = File(...), reuse: bool = False,
                 vision_enabled: bool = Form(False), model_ref: str = Form('auto_latest'),
                 auto_analyze: bool = Form(True)):
    try:
        vision_options = await upload_options(vision_enabled, model_ref)
    except Exception as exc:
        await file.close()
        raise HTTPException(400, safe_error(exc)) from None
    if not (file.filename or '').lower().endswith('.pdf'):
        raise HTTPException(400, 'Choose a PDF file')
    temporary = ledger.root / f'upload-{uuid4().hex}.pdf'
    digest = hashlib.sha256()
    try:
        with temporary.open('wb') as stream:
            while chunk := await file.read(1024*1024):
                digest.update(chunk)
                stream.write(chunk)
        with temporary.open('rb') as stream:
            if b'%PDF-' not in stream.read(1024):
                raise HTTPException(400, 'File is not a valid PDF')
        if reuse:
            previous=next((p for p in ledger.projects() if p['digest']==digest.hexdigest()
                           and p.get('vision_options') == vision_options),None)
            if previous:
                if (auto_analyze and not previous.get('analysis_queued') and previous['status'] != 'running'
                        and (not previous.get('run_id') or previous['status'] in ('failed', 'interrupted'))):
                    await analyze(previous['id'])
                return ledger.project(previous['id'])
        try:
            if remote_mode():
                pages = await run_pdf(pdf_metadata, temporary)
                page_count = len(pages)
            else:
                pages = await run_pdf(index_pdf, temporary, timeout=3600)
                page_count = len(pages)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        except Exception:
            raise HTTPException(400, 'PDF could not be opened or indexed') from None
        name = (file.filename or 'Drawing set.pdf').replace('\\', '/').split('/')[-1][:180]
        project = ledger.create(name, digest.hexdigest())
        folder = ledger.root / project['id']
        folder.mkdir()
        temporary.replace(folder / 'source.pdf')
        for page in pages:
            ledger.put('pages', project['id'], page['number'], page)
        ledger.update(project['id'], status='indexing' if remote_mode() else 'ready',
            stage='Indexing saved PDF' if remote_mode() else 'PDF indexed. Ready for analysis.',
            page_count=page_count, vision_options=vision_options, index_complete=not remote_mode())
        ledger.event(project['id'], 'upload', dict(message=f'Saved {page_count} PDF pages'))
        if remote_mode():
            jobs[project['id']] = asyncio.create_task(index_project(project['id']))
        if auto_analyze:
            await analyze(project['id'])
        return ledger.project(project['id'])
    finally:
        temporary.unlink(missing_ok=True)
        await file.close()


async def index_project(pid):
    """Accept large uploads before OCR/indexing can exceed a proxy response timeout."""
    try:
        ledger.update(pid, status='indexing', stage='Indexing saved PDF', index_complete=False)
        source = ledger.root/pid/'source.pdf'
        if not ledger.rows('pages', pid):
            for page in await run_pdf(pdf_metadata, source):
                ledger.put('pages', pid, page['number'], page)

        def progress(event):
            if event['kind'] == 'page':
                page = event['page']
                ledger.put('pages', pid, page['number'], page)
                ledger.update(pid, indexed_pages=page['number'])
            else:
                ledger.update(pid, stage=f"Indexing page {event['page']} of {event['total']}; takeoff starts afterward")

        pages = await run_pdf(index_pdf, source, progress=progress, timeout=3600)
        for page in pages:
            ledger.put('pages', pid, page['number'], page)
        ledger.update(pid, status='ready', stage='PDF indexed. Ready for analysis.', index_complete=True, indexed_pages=len(pages))
        ledger.event(pid, 'index', dict(message=f'Indexed {len(pages)} PDF pages'))
    except asyncio.CancelledError:
        ledger.update(pid, status='cancelled', stage='Indexing cancelled; original PDF retained', analysis_queued=False)
        raise
    except Exception:
        logging.getLogger(__name__).exception('PDF indexing failed for project %s', pid)
        ledger.update(pid, status='failed', stage='PDF indexing failed; original retained for retry', warnings=['PDF could not be indexed'])


def systems_for_review(pid, project):
    systems = current_rows('systems', pid, project)
    warnings = shared_span_warnings(systems)
    return [dict(s, measurement_review=confirmation_state(s), measurements=measurements_with_warnings(s, warnings))
            for s in systems]


@app.get('/api/projects/{pid}')
def detail(pid: str):
    project = project_or_404(pid)
    pages = [{k: v for k, v in p.items() if k not in ('text', 'lines')} for p in ledger.rows('pages', pid)]
    events = ledger.events(pid)
    usage = dict(input_tokens=0, output_tokens=0, total_tokens=0, cached_tokens=0, cache_hits=0)
    for event in events:
        if event['kind'] == 'usage':
            u = event.get('usage', {})
            for key in ('input_tokens', 'output_tokens', 'total_tokens'):
                usage[key] += u.get(key, 0)
            usage['cached_tokens'] += (u.get('input_tokens_details') or {}).get('cached_tokens', 0)
        elif event['kind'] == 'cache':
            usage['cache_hits'] += 1
    return dict(project=project, pages=pages, evidence=current_rows('evidence', pid, project),
                systems=systems_for_review(pid, project), events=events[-120:], usage=usage)


@app.post('/api/projects/{pid}/analyze', status_code=202)
async def analyze(pid: str):
    project = project_or_404(pid)
    pending = jobs.get(pid)
    indexing = pending and not pending.done() and project['status'] == 'indexing' and not project.get('analysis_queued')
    if pending and not pending.done() and not indexing:
        raise HTTPException(409, 'This drawing set is already running')
    takeoff_name = model_name(settings.takeoff_model)
    ledger.update(pid, status='indexing' if indexing else 'running',
                  stage=f'Indexing saved PDF; {takeoff_name} takeoff queued' if indexing else f'Starting {takeoff_name} takeoff',
                  warnings=[], feature_completion=None, analysis_queued=bool(indexing))
    async def measure_and_complete():
        if indexing:
            await pending
        elif not project.get('index_complete', bool(ledger.rows('pages', pid))):
            await index_project(pid)
        ledger.update(pid, analysis_queued=False)
        if ledger.project(pid)['status'] in ('failed', 'cancelled'):
            return
        # Feature completion runs only when a client asks for it (complete-measurements, or a Builder measurement
        # review): run after every take-off, it repeated the backup review's work and kept Builder waiting.
        await Pipeline(ledger, pid).run()
    task = asyncio.create_task(measure_and_complete())
    jobs[pid] = task
    return dict(status='running')


@app.post('/api/projects/{pid}/complete-measurements', status_code=202)
async def complete_measurements(pid: str, body: dict):
    project = project_or_404(pid)
    if pid in jobs and not jobs[pid].done():
        return dict(status='running', stage=project['stage'])
    target = str(body.get('target_canopy') or '').strip()
    systems = current_rows('systems', pid, project)
    if not systems or target and not any(target.casefold() in (s['id'].casefold(), s['name'].casefold()) for s in systems):
        raise HTTPException(400, 'No matching identified canopies are available. Run the initial canopy audit first.')
    completer = FeatureCompleter(ledger, pid, target)
    ledger.update(pid, status='running', stage='Starting automatic source measurement completion')
    jobs[pid] = asyncio.create_task(completer.run())
    return dict(status='running')


@app.post('/api/projects/{pid}/systems/{sid}/confirmation')
def confirm_measurements(pid: str, sid: str, body: dict):
    return save_confirmation(ledger, pid, sid, body)


@app.post('/api/projects/{pid}/cancel')
async def cancel(pid: str):
    project_or_404(pid)
    task = jobs.get(pid)
    if task and not task.done():
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    return dict(status=ledger.project(pid)['status'])


@app.get('/api/projects/{pid}/pages/{number}/image')
async def page_image(pid: str, number: int):
    project = project_or_404(pid)
    if not 1 <= number <= project.get('page_count', 0):
        raise HTTPException(404, 'Page not found')
    path = ledger.root / pid / f'page-{number}.png'
    if not path.exists():
        try:
            data = await run_pdf(render, ledger.root / pid / 'source.pdf', number, 3000)
        except (ValueError, TimeoutError):
            raise HTTPException(503, 'This page could not be rendered yet. Retry the page.') from None
        temp = path.with_name(f'{path.stem}-{uuid4().hex}.tmp')
        temp.write_bytes(data)
        temp.replace(path)
    return FileResponse(path, media_type='image/png')


@app.get('/api/projects/{pid}/pages/{number}/text')
def page_text(pid: str, number: int):
    project_or_404(pid)
    page = next((p for p in ledger.rows('pages', pid) if p['number'] == number), None)
    if not page:
        raise HTTPException(404, 'Page not found')
    return dict(text=page['text'], source=page['text_source'], lines=page['lines'])


@app.get('/api/projects/{pid}/source.pdf')
def source(pid: str):
    project = project_or_404(pid)
    return FileResponse(ledger.root / pid / 'source.pdf', media_type='application/pdf', filename=project['name'])


@app.get('/api/projects/{pid}/export.json')
def export_json(pid: str):
    project = project_or_404(pid)
    payload = dict(schema_version=1, project=project, pages=ledger.rows('pages', pid),
                   evidence=current_rows('evidence', pid, project), systems=systems_for_review(pid, project), events=ledger.events(pid))
    return Response(json.dumps(payload, indent=2), media_type='application/json', headers={'Content-Disposition': 'attachment; filename="canopy-ledger.json"'})


def csv_safe(value):
    value = str(value if value is not None else '')
    return "'" + value if value.startswith(('=', '+', '-', '@', '\t', '\r')) else value


@app.get('/api/projects/{pid}/export.csv')
def export_csv(pid: str):
    project = project_or_404(pid)
    output = io.StringIO(newline='')
    writer = csv.writer(output)
    writer.writerow(['System', 'Name', 'Type', 'Location', 'Orientation', 'Review status', 'Dimension', 'Segment', 'Value mm', 'Value ft', 'Method', 'Sheet', 'PDF page', 'View', 'Scale', 'Start x', 'Start y', 'End x', 'End y', 'Evidence', 'Issues'])
    for s in current_rows('systems', pid, project):
        for m in s.get('measurements') or [{}]:
            writer.writerow([csv_safe(v) for v in [s['id'], s['name'], s['canopy_type'], s['location'], s['orientation'], s['review_status'],
                m.get('kind'), m.get('segment'), m.get('value_mm'), m.get('value_ft'), m.get('method'), m.get('sheet_code'), m.get('page'),
                m.get('view_title'), (m.get('scale') or {}).get('label'), (m.get('start') or {}).get('x'), (m.get('start') or {}).get('y'),
                (m.get('end') or {}).get('x'), (m.get('end') or {}).get('y'), m.get('basis'), '; '.join(s.get('issues', []) + m.get('issues', []))]])
    return Response('\ufeff' + output.getvalue(), media_type='text/csv', headers={'Content-Disposition': 'attachment; filename="canopy-measurements.csv"'})


@app.get('/api/projects/{pid}/annotated.pdf')
async def annotated_pdf(pid: str):
    project = project_or_404(pid)
    systems = current_rows('systems', pid, project)

    data = await run_pdf(annotate_pdf, ledger.root / pid / 'source.pdf', systems)
    return Response(data, media_type='application/pdf', headers={'Content-Disposition': 'attachment; filename="canopy-annotated.pdf"'})


from .tudelu import create_tudelu_router
app.include_router(create_tudelu_router(lambda: ledger, upload, analyze, cancel, page_image, source, complete_measurements))
app.include_router(create_tudelu_router(lambda: ledger, upload, analyze, cancel, page_image, source, complete_measurements, prefix='/api/vectrim', vision_default=True))
app.include_router(create_tudelu_router(lambda: ledger, upload, analyze, cancel, page_image, source, complete_measurements, prefix='/api/gpt', vision_default=False))
app.include_router(access_router)
app.include_router(yolo_router)
app.mount('/', StaticFiles(directory=Path(__file__).parent / 'static', html=True), name='frontend')
