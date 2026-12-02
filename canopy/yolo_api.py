"""VECTRIM's model API facade. Keep inference on the existing remote YOLO service.

This app ships no model weights, SAM runtime, training UI or local GPU backend.
The protocol preserves native PDF coordinates and pinned model references.
"""
import os
import re
import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask
from .service_access import require_service


router = APIRouter(prefix='/api/yolo', dependencies=[Depends(require_service)])
ID = r'[a-f0-9]{32}'
READ = re.compile(rf'^(health|model-weights(?:/resolve)?|jobs/{ID}(?:/(?:result|overlay|artifacts|drawing\.svg))?|documents/{ID}(?:/result|/pages/[1-9]\d*/(?:overlay|drawing\.svg))?)$')
WRITE = re.compile(rf'^(jobs|documents|documents/compose|(?:jobs|documents)/{ID}/retry|documents/{ID}/pages/[1-9]\d*/retry)$')


@router.api_route('/{path:path}', methods=['GET', 'POST'])
async def yolo_request(path: str, request: Request):
    if not (READ if request.method == 'GET' else WRITE).fullmatch(path):
        raise HTTPException(404, 'Unknown YOLO operation')
    base = os.getenv('CANOPY_YOLO_API_URL', '').rstrip('/')
    if not base:
        raise HTTPException(503, 'YOLO upstream is not configured')
    if '/api/yolo' in base:
        raise HTTPException(503, 'YOLO upstream must not point back to this facade')
    headers = {key: request.headers[key] for key in ('content-type', 'accept') if key in request.headers}
    token = os.getenv('CANOPY_YOLO_API_TOKEN')
    if token:
        headers['Authorization'] = f'Bearer {token}'
    client = httpx.AsyncClient(timeout=httpx.Timeout(300, write=900), follow_redirects=False)
    try:
        upstream = await client.send(client.build_request(request.method, f'{base}/{path}',
            params=list(request.query_params.multi_items()), headers=headers,
            content=request.stream() if request.method == 'POST' else None), stream=True)
    except httpx.HTTPError:
        await client.aclose()
        raise HTTPException(502, 'The remote YOLO service is unavailable') from None
    async def close():
        await upstream.aclose()
        await client.aclose()
    if upstream.is_redirect:
        await close()
        raise HTTPException(502, 'Unexpected YOLO upstream redirect')
    # Decode upstream transport compression because this response deliberately
    # omits its Content-Encoding and Content-Length headers.
    return StreamingResponse(upstream.aiter_bytes(), status_code=upstream.status_code,
        headers={key:upstream.headers[key] for key in ('content-type','content-disposition') if key in upstream.headers},
        background=BackgroundTask(close))
