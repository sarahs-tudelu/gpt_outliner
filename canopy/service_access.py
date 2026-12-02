"""Shared service authentication; API credentials are never sent to the browser."""
import hmac
import os
import base64
import hashlib
import json
import time
from fastapi import APIRouter, Header, HTTPException, Request
from fastapi.responses import JSONResponse

COOKIE = 'canopy_atlas_session'
SESSION_SECONDS = 12 * 60 * 60
_attempts = {}
router = APIRouter()


def remote_mode():
    return os.getenv('CANOPY_REMOTE', '0') == '1'


def service_authorized(authorization):
    tokens = [os.getenv('CANOPY_BUILDER_TOKEN', ''), os.getenv('CANOPY_VECTRIM_CLIENT_TOKEN', '')]
    return any(token and hmac.compare_digest(authorization or '', f'Bearer {token}') for token in tokens)


def require_service(authorization: str = Header(default='')):
    if not service_authorized(authorization):
        raise HTTPException(401, 'Canopy Atlas service authorization required')


def session_authorized(request):
    secret = os.getenv('CANOPY_SESSION_SECRET', '')
    token = request.cookies.get(COOKIE, '')
    if not secret or '.' not in token:
        return False
    body, signature = token.rsplit('.', 1)
    expected = hmac.new(secret.encode(), body.encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(signature, expected):
        return False
    try:
        expires = json.loads(base64.urlsafe_b64decode(body+'='*(-len(body)%4)))['expires']
        return time.time() < expires <= time.time()+SESSION_SECONDS
    except (ValueError, KeyError, TypeError):
        return False


def authorized(request):
    return service_authorized(request.headers.get('authorization')) or session_authorized(request)


@router.get('/api/session')
def session(request: Request):
    return dict(remote=remote_mode(), authenticated=not remote_mode() or authorized(request))


@router.post('/api/login')
async def login(request: Request):
    password, secret = os.getenv('CANOPY_WEB_PASSWORD', ''), os.getenv('CANOPY_SESSION_SECRET', '')
    if not remote_mode() or not password or not secret:
        raise HTTPException(503, 'Password access is not configured')
    ip = request.client.host if request.client else 'unknown'
    now = time.monotonic()
    for key in list(_attempts):
        if now - _attempts[key][0] > 600:
            del _attempts[key]
    if _attempts.get(ip, (0, 0))[1] >= 10:
        raise HTTPException(429, 'Too many sign-in attempts. Retry in ten minutes.')
    try:
        data = await request.json()
    except ValueError:
        raise HTTPException(400, 'Enter the workspace password') from None
    supplied = data.get('password', '') if isinstance(data, dict) else ''
    if not isinstance(supplied, str) or not hmac.compare_digest(supplied.encode(), password.encode()):
        started, count = _attempts.get(ip, (now, 0)); _attempts[ip] = (started, count+1)
        raise HTTPException(401, 'Incorrect workspace password')
    _attempts.pop(ip, None)
    body = base64.urlsafe_b64encode(json.dumps(dict(expires=int(time.time())+SESSION_SECONDS)).encode()).decode().rstrip('=')
    signature = hmac.new(secret.encode(), body.encode(), hashlib.sha256).hexdigest()
    response = JSONResponse(dict(authenticated=True))
    response.set_cookie(COOKIE, body+'.'+signature, max_age=SESSION_SECONDS, httponly=True,
                        secure=remote_mode() or request.url.scheme=='https', samesite='strict')
    return response


@router.post('/api/logout')
def logout():
    response = JSONResponse(dict(authenticated=False)); response.delete_cookie(COOKIE)
    return response
