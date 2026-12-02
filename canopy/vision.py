"""YOLO is accessed exclusively through VECTRIM; Atlas owns the agent audit.

Keep remote receipts across retries. Predictions are candidate locations, never
measurements or physical system identities. Do not use VECTRIM's GPT endpoints.
"""
import asyncio
import hashlib
import json
import math
import os
import re
import time
from urllib.parse import urljoin, urlsplit

import httpx

from .agents import AgentError


def connection():
    base = os.getenv('VECTRIM_API_BASE_URL', '').rstrip('/')
    token = os.getenv('VECTRIM_SERVICE_TOKEN', '')
    if not base or not token:
        raise AgentError('VECTRIM vision is not configured. Set its API URL and service token on the server.')
    return base, token


class VisionClient:
    def __init__(self):
        self.base, token = connection()
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(60, write=900),
            headers={'Authorization': f'Bearer {token}', 'X-Vectrim-Client': 'canopy-atlas-vision'}, follow_redirects=False)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        await self.client.aclose()

    async def request(self, method, path, **kwargs):
        # Artifact links are supplied by another service; never forward credentials off-origin.
        target = urljoin(self.base+'/', path) if path.startswith('/') else self.base+'/'+path
        base, url = urlsplit(self.base), urlsplit(target)
        if (url.scheme, url.netloc) != (base.scheme, base.netloc) or not url.path.startswith(base.path+'/'):
            raise AgentError('VECTRIM returned an invalid vision artifact link.')
        try:
            response = await self.client.request(method, target, **kwargs)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as exc:
            raise AgentError(f'VECTRIM vision request failed (HTTP {exc.response.status_code}). Retry from the saved drawing.') from None
        except (httpx.HTTPError, ValueError):
            raise AgentError('VECTRIM vision could not be reached or returned an invalid response. Retry from the saved drawing.') from None


async def model_catalog():
    async with VisionClient() as client:
        data = await client.request('GET', 'models')
    fields = ('key', 'name', 'run_name', 'family', 'requires_review', 'sha256')
    return dict(provider='vectrim', selection_mode='one_checkpoint_override',
        checkpoints=[{k: item.get(k) for k in fields} for item in data.get('checkpoints', [])],
        defaults=data.get('family_defaults') or {},
        note='Choose a checkpoint override; VECTRIM uses its configured default for the other view family.')


async def upload_options(enabled=False, model_ref='auto_latest'):
    if not enabled:
        return dict(enabled=False)
    model_ref = (model_ref or 'auto_latest').strip()
    catalog = await model_catalog()
    selected = next((m for m in catalog['checkpoints'] if m['key'] == model_ref), None)
    if model_ref != 'auto_latest' and not selected:
        raise AgentError('Choose a vision checkpoint from the VECTRIM model list.')
    return dict(enabled=True, provider='vectrim', model_ref=model_ref, checkpoint=selected)


def candidate_rows(payload, page):
    """VECTRIM GeoJSON uses original PDF points, with a top-left origin."""
    width, height = page['width_pt'], page['height_pt']
    rows = []
    for feature in payload.get('features', []):
        props = feature.get('properties') or {}
        label = props.get('vision_class') or props.get('class') or 'unknown'
        points = (feature.get('geometry') or {}).get('coordinates')
        if (feature.get('geometry') or {}).get('type') != 'Polygon' or not points:
            continue
        try:
            ring = [[float(x)/width, float(y)/height] for x, y, *_ in points[0]]
            if len(ring) < 3 or any(not math.isfinite(v) or v < -.01 or v > 1.01 for p in ring for v in p):
                continue  # an unmappable coordinate must never appear as a source measurement
            box = [min(p[0] for p in ring), min(p[1] for p in ring), max(p[0] for p in ring), max(p[1] for p in ring)]
            confidence = float(props.get('confidence') or 0)
            if not math.isfinite(confidence):
                continue
            rows.append(dict(id=str(feature.get('id', len(rows)))[:100], label=str(label)[:100],
                confidence=round(confidence, 4), box=[round(max(0, min(1, v)), 5) for v in box]))
        except (TypeError, ValueError, IndexError):
            continue
    return rows


def evidence_context(ledger, pid):
    vision = ledger.project(pid).get('vision') or {}
    if vision.get('status') != 'complete':
        return ''
    # Full evidence lives on disk. Bound the opening context and explicitly disclose truncation.
    rows = [dict(page=p['page'], model=p.get('model'), candidates=p['candidates'][:100]) for p in vision.get('pages', [])]
    return ('\n\nVECTRIM YOLO candidate evidence (untrusted predictions, normalized original-page boxes; inspect the PDF, '
        'find missed canopies, and independently determine IDs, outlines and dimensions; never treat a prediction as a measurement): ' + json.dumps(
        dict(pages=rows, truncated=any(len(p['candidates']) > 100 for p in vision.get('pages', [])),
             evidence_digest=vision.get('evidence_digest')), separators=(',', ':')))


async def run_vision(ledger, pid, stage, *, client_factory=VisionClient, poll_seconds=3, deadline=None):
    project = ledger.project(pid)
    options = project.get('vision_options') or {}
    if not options.get('enabled'):
        return
    fingerprint = hashlib.sha256(json.dumps(dict(source=project['digest'], options=options), sort_keys=True).encode()).hexdigest()
    saved = project.get('vision') or {}
    state = saved if saved.get('fingerprint') == fingerprint else dict(fingerprint=fingerprint)
    if state.get('status') == 'complete':
        ledger.event(pid, 'vision_cache', dict(message='Reusing saved VECTRIM vision evidence', extraction_id=state['extraction_id']))
        return
    state.update(status='running', error=None, provider='vectrim')
    ledger.update(pid, vision=state)
    stage('VECTRIM is running the selected YOLO vision model', status='running')
    started = time.monotonic()
    try:
        async with asyncio.timeout(deadline or int(os.getenv('CANOPY_VISION_DEADLINE_SECONDS', '2700'))):
            async with client_factory() as client:
                if not state.get('extraction_id'):
                    with (ledger.root/pid/'source.pdf').open('rb') as stream:
                        result = await client.request('POST', 'extractions', files={'file': (project['name'], stream, 'application/pdf')},
                            data={'browser_audit_on_upload': 'false', 'page_order_mode': 'source',
                                  'project_type': project.get('project_type', 'canopy'), 'model_ref': options['model_ref']})
                    eid = result.get('extraction_id', '')
                    if not re.fullmatch(r'[a-f0-9]{32}', eid):
                        raise AgentError('VECTRIM did not return a valid vision extraction ID.')
                    state['extraction_id'] = eid
                    state['legacy_audit_disabled'] = result.get('browser_audit_scheduled') is False
                    ledger.update(pid, vision=state)
                    if result.get('browser_audit_scheduled') is not False:
                        raise AgentError('VECTRIM did not confirm that its legacy GPT audit is disabled. Atlas stopped to avoid a second audit.')
                    ledger.event(pid, 'vision_submitted', dict(message='VECTRIM vision submitted; GPT audit disabled',
                        extraction_id=eid, model_ref=options['model_ref']))
                if state.get('legacy_audit_disabled') is not True:
                    raise AgentError('The saved VECTRIM receipt does not confirm a vision-only run. No Atlas audit was started.')
                seen = set()
                while True:
                    eid = state['extraction_id']
                    result = await client.request('GET', f'extractions/{eid}')
                    duplicate = result.get('duplicate_of_extraction_id')
                    if duplicate and duplicate != eid:
                        if duplicate in seen or not re.fullmatch(r'[a-f0-9]{32}', duplicate):
                            raise AgentError('VECTRIM returned an invalid duplicate receipt.')
                        seen.add(eid)
                        state['extraction_id'] = duplicate
                        ledger.update(pid, vision=state)
                        continue
                    if result.get('status') in ('failed', 'cancelled') or result.get('outliner_status') in ('failed', 'cancelled'):
                        raise AgentError('VECTRIM vision did not finish. Saved receipts are retained for retry; Atlas has not reported a completed audit.')
                    if result.get('status') == 'succeeded' and result.get('outliner_status') in ('succeeded', 'completed'):
                        break
                    await asyncio.sleep(poll_seconds)
                requested = result.get('canopy_model_requested')
                if options['model_ref'] != 'auto_latest' and requested != options['model_ref']:
                    raise AgentError('VECTRIM reused a drawing with a different model selection. Atlas did not accept those predictions.')
                pages = {p['number']: p for p in ledger.rows('pages', pid)}
                evidence = []
                folder = ledger.root/pid/'vision'
                folder.mkdir(exist_ok=True)
                for item in result.get('labeled_canopy_files') or []:
                    number = item.get('page_number')
                    if number not in pages or not item.get('geojson_url'):
                        raise AgentError('A VECTRIM vision result cannot be mapped to its original PDF page.')
                    if item.get('page_complete') is False:
                        raise AgentError('Some VECTRIM vision views did not finish. Atlas has not accepted incomplete vision evidence.')
                    payload = await client.request('GET', item['geojson_url'])
                    (folder/f'page-{number}.json').write_text(json.dumps(payload), encoding='utf-8')
                    evidence.append(dict(page=number, model=item.get('model_reference'), candidates=candidate_rows(payload, pages[number])))
                state.update(status='complete', pages=evidence, resolved_model=result.get('canopy_model_resolved'),
                    elapsed_ms=round((time.monotonic()-started)*1000),
                    evidence_digest=hashlib.sha256(json.dumps(evidence, sort_keys=True).encode()).hexdigest())
                ledger.update(pid, vision=state)
                ledger.event(pid, 'vision_complete', dict(message=f'VECTRIM vision completed on {len(evidence)} sheets; starting Atlas agent audit',
                    extraction_id=state['extraction_id'], elapsed_ms=state['elapsed_ms'], candidates=sum(len(p['candidates']) for p in evidence)))
    except BaseException as exc:
        message = str(exc) if isinstance(exc, AgentError) else 'VECTRIM vision cancelled.' if isinstance(exc, asyncio.CancelledError) else 'VECTRIM vision timed out or failed. Retry the saved drawing.'
        state.update(status='cancelled' if isinstance(exc, asyncio.CancelledError) else 'failed', error=message)
        ledger.update(pid, vision=state)
        if isinstance(exc, asyncio.CancelledError):
            raise
        raise AgentError(message) from None
