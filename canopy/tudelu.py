"""Service-authenticated integration for Tudelu Builder; no legacy audit worker."""
import asyncio
import json
from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from .tudelu_presenter import snapshot, summary_answer
from .service_access import require_service
from .building_evidence import BuildingEvidenceRequest, read_building_evidence, select_pages, validate_request_size


def create_tudelu_router(get_db, upload, analyze, cancel, page_image, source, complete_measurements, prefix='/api/tudelu', vision_default=False):
    router=APIRouter(prefix=prefix, dependencies=[Depends(require_service)])

    def state(pid):
        value=snapshot(get_db(),pid)
        if value is None:
            raise HTTPException(404, 'Drawing not found in Canopy Atlas. Reattach the saved original PDF to migrate it.')
        return value

    @router.get('/auth/automation-session')
    def access():
        return dict(access='automation', provider='canopy-atlas')

    @router.post('/extractions', status_code=201)
    async def ingest(file: UploadFile=File(...), project_type: str=Form('canopy'), browser_audit_on_upload: str=Form('true'),
                     model_ref: str=Form('auto_latest'), vision_enabled: bool=Form(vision_default)):
        if prefix == '/api/gpt':
            vision_enabled = False  # GPT clients must never trigger a second YOLO pass.
        # The adapter owns auto-start so project metadata and its audit opt-out apply first.
        p=await upload(file, reuse=True, model_ref=model_ref, vision_enabled=vision_enabled, auto_analyze=False)
        get_db().update(p['id'], project_type=project_type)
        if browser_audit_on_upload!='false' and not p.get('run_id') and not p.get('analysis_queued') and p['status']!='running':
            await analyze(p['id'])
        return state(p['id'])

    @router.get('/models')
    async def models():
        from .vision import model_catalog
        from .agents import safe_error
        try:
            return await model_catalog()
        except Exception as exc:
            raise HTTPException(503, safe_error(exc)) from None

    @router.post('/extractions/{pid}/browser-audit', status_code=202)
    @router.post('/extractions/{pid}/browser-audit/start', status_code=202)
    async def start_audit(pid: str):
        state(pid)
        if get_db().project(pid)['status'] not in ('running', 'indexing'):
            await analyze(pid)
        return dict(provider='canopy-atlas', browser_audit=state(pid)['browser_audit'])

    @router.get('/extractions/{pid}')
    def extraction(pid: str):
        return state(pid)

    @router.post('/extractions/{pid}/building-evidence')
    async def building_evidence(pid: str, request: BuildingEvidenceRequest):
        state(pid)
        db = get_db()
        try:
            validate_request_size(request)
            pages = select_pages(db.rows('pages', pid), request.pages)
        except ValueError as error:
            raise HTTPException(422, str(error)) from None
        try:
            return await read_building_evidence(db, pid, request, pages)
        except Exception as error:
            from .agents import safe_error
            raise HTTPException(503, safe_error(error)) from None

    @router.get('/extractions/{pid}/browser-audit')
    def audit(pid: str):
        return dict(browser_audit=state(pid)['browser_audit'])

    @router.get('/extractions/{pid}/browser-audit/live')
    def live(pid: str):
        return dict(browser_audit_live=state(pid)['browser_audit_live'])

    @router.post('/extractions/{pid}/browser-audit/stop')
    async def stop(pid: str):
        state(pid)
        await cancel(pid)
        return dict(browser_audit=state(pid)['browser_audit'])

    @router.get('/extractions/{pid}/page-image/{number}')
    async def page(pid: str, number: int):
        state(pid)
        return await page_image(pid, number)

    @router.get('/extractions/{pid}/pdf')
    def pdf(pid: str):
        state(pid)
        return source(pid)

    @router.post('/questions/stream')
    async def question(body: dict):
        ids=list(dict.fromkeys(body.get('extraction_ids', [])))
        if not ids or any(not isinstance(pid,str) or not get_db().project(pid) for pid in ids):
            raise HTTPException(400, 'Attach a drawing available in Canopy Atlas')
        text=str(body.get('question','')).strip()
        if not text:
            raise HTTPException(400, 'Question is required')
        async def events():
            try:
                if body.get('review_measurements') is True:
                    from .measurement_review import measurement_review_answer
                    for pid in ids:
                        await complete_measurements(pid, body)
                    while any(get_db().project(pid)['status'] in ('running', 'indexing') for pid in ids):
                        yield event(dict(type='status', stage='canopy-atlas', text='; '.join(get_db().project(pid)['stage'] for pid in ids)))
                        await asyncio.sleep(2)
                    failures = [get_db().project(pid).get('feature_completion') or {} for pid in ids]
                    failure = next((f for f in failures if f.get('status') == 'failed'), None)
                    if failure:
                        yield event(dict(type='error', message=failure.get('error', 'Source completion could not finish. Retry the saved task.')))
                        return
                    result=measurement_review_answer([state(pid) for pid in ids], str(body.get('target_canopy', '')).strip())
                elif body.get('browser_control')=='force':
                    for pid in ids:
                        p=get_db().project(pid)
                        rerun=text.lower().startswith('rerun the full canopy atlas canopy audit')
                        if p['status'] not in ('running', 'indexing'):
                            if not rerun and p.get('run_id') and (p.get('feature_completion') or {}).get('status') in ('failed', 'cancelled', 'running'):
                                await complete_measurements(pid, {})
                            elif rerun or not p.get('run_id') or p['status'] in ('cancelled','failed','interrupted'):
                                await analyze(pid)
                    while any(get_db().project(pid)['status'] in ('running', 'indexing') for pid in ids):
                        yield event(dict(type='status',stage='canopy-atlas',text='; '.join(get_db().project(pid)['stage'] for pid in ids)))
                        await asyncio.sleep(10)
                    failure = next((get_db().project(pid).get('feature_completion') for pid in ids
                                    if (get_db().project(pid).get('feature_completion') or {}).get('status') == 'failed'), None)
                    if failure:
                        yield event(dict(type='error', message=failure.get('error', 'Source completion could not finish. Retry the saved task.')))
                        return
                    answers=[summary_answer(state(pid)) for pid in ids]
                    result=dict(provider='canopy-atlas',answer='\n\n'.join(a['answer'] for a in answers),
                                audit_complete=all(a['audit_complete'] for a in answers),
                                citations=[c for a in answers for c in a['citations']],
                                selected_canopies=[c for a in answers for c in a['selected_canopies']])
                else:
                    from .questions import answer_question
                    task=asyncio.create_task(answer_question(get_db(),ids,text,body.get('conversation',[])))
                    try:
                        while not task.done():
                            yield event(dict(type='status',stage='canopy-atlas',text='Reading the saved evidence and source sheets…'))
                            await asyncio.wait({task},timeout=10)
                        result=await task
                    finally:
                        if not task.done():
                            task.cancel()
                            await asyncio.gather(task,return_exceptions=True)
                yield event(dict(type='result',answer=result,documents=[dict(extraction_id=pid,name=get_db().project(pid)['name']) for pid in ids],pages=result['citations']))
            except asyncio.CancelledError:
                raise
            except Exception:
                yield event(dict(type='error',message='Canopy Atlas could not complete this question. Your saved drawing evidence is retained.'))
        return StreamingResponse(events(),media_type='application/x-ndjson',headers={'Cache-Control':'no-store'})
    return router


def event(value):
    return json.dumps(value)+'\n'
