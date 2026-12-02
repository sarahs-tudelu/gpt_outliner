"""Check a deployed release without printing secrets; --live runs a paid fixture."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import boto3
import httpx

root = Path(__file__).resolve().parents[1]
record = json.loads((root/'tmp/atlas-aws-deployment.json').read_text())
args = argparse.ArgumentParser()
args.add_argument('--live', action='store_true', help='Run a new synthetic PDF through the real Atlas agent')
options = args.parse_args()
values = json.loads(boto3.client('secretsmanager', region_name='us-east-1').get_secret_value(
    SecretId=record['secret_arn'])['SecretString'])
checks = {}


def check(name, condition):
    if not condition:
        raise AssertionError(name)
    checks[name] = True
    print(name+': passed', flush=True)


with httpx.Client(base_url=record['public_url'], timeout=60) as browser:
    health = browser.get('/api/health').raise_for_status().json()
    check('exact release', health.get('release') == record['release'])
    check('Atlas frontend', 'Canopy Atlas' in browser.get('/').raise_for_status().text)
    check('anonymous drawings denied', browser.get('/api/projects').status_code == 401)
    check('anonymous service denied', browser.get('/api/gpt/auth/automation-session').status_code == 401)
    check('initial session signed out', browser.get('/api/session').json()['authenticated'] is False)
    check('wrong password denied', browser.post('/api/login', json={'password':'invalid-smoke-password'}).status_code == 401)
    login = browser.post('/api/login', json={'password':values['web_password']}).raise_for_status()
    cookie = login.headers.get('set-cookie', '').lower()
    check('secure password session', all(v in cookie for v in ('secure', 'httponly', 'samesite=strict')))
    check('signed in', browser.get('/api/session').json()['authenticated'] is True)
    projects = browser.get('/api/projects').raise_for_status().json()
    check('migrated drawings', len(projects) >= 12)
    check('browser cannot use service APIs', browser.get('/api/yolo/health').status_code == 401)
    known = '1cdefcef546d4d948d4af809507e5e84'
    state = browser.get(f'/api/projects/{known}').raise_for_status().json()
    systems = state['systems']
    check('saved canopy evidence', len(systems) == 1 and systems[0]['id'] == 'C-01')
    original = browser.get(f'/api/projects/{known}/source.pdf').raise_for_status().content
    local = (root/'data'/known/'source.pdf').read_bytes()
    check('original PDF preserved', hashlib.sha256(original).digest() == hashlib.sha256(local).digest())
    page = browser.get(f'/api/projects/{known}/pages/1/image').raise_for_status()
    check('source image regenerated', page.headers['content-type'].startswith('image/') and len(page.content)>1000)
    check('OpenAI credential and models', browser.post('/api/connection-check').raise_for_status().json()['ok'])
    models = browser.get('/api/vision/models').raise_for_status().json()
    check('native VECTRIM model picker', len(models.get('checkpoints', []))>0)
    browser.post('/api/logout').raise_for_status()
    check('logout revokes browser access', browser.get('/api/projects').status_code == 401)

with httpx.Client(base_url=record['public_url'], timeout=60,
                  headers={'Authorization':'Bearer '+values['builder_token']}) as service:
    check('GPT service authentication', service.get('/api/gpt/auth/automation-session').raise_for_status().json()['provider']=='canopy-atlas')
    check('saved GPT extraction', service.get(f'/api/gpt/extractions/{known}').raise_for_status().json()['extraction_id']==known)
    check('YOLO health', service.get('/api/yolo/health').status_code==200)
    catalog = service.get('/api/yolo/model-weights').raise_for_status().json()
    check('YOLO catalog', bool(catalog))
    check('global vision changes denied', service.post('/api/yolo/model-weights/select', json={}).status_code==404)
    browser_result=root/'tmp/remote-browser-result.json'
    if browser_result.exists():
        browser_pid=json.loads(browser_result.read_text())['uploadedProject']
        uploaded=service.get(f'/api/projects/{browser_pid}').raise_for_status().json()
        check('browser upload survived redeployment', uploaded['project']['page_count']==3)

    if options.live:
        sys.path.insert(0, str(root/'scripts'))
        from create_demo import create
        source = create(root/'tmp'/'remote-acceptance.pdf')
        with source.open('rb') as stream:
            upload = service.post('/api/gpt/extractions', files={'file':('Remote synthetic acceptance.pdf',stream,'application/pdf')},
                data={'vision_enabled':'true'}).raise_for_status().json()
        pid = upload['extraction_id']
        print('live project: '+pid, flush=True)
        deadline = time.monotonic()+1200
        stage = None
        while time.monotonic()<deadline:
            current = service.get(f'/api/projects/{pid}').raise_for_status().json()
            project = current.get('project', current)
            if project['stage'] != stage:
                stage = project['stage']; print(stage, flush=True)
            if project['status'] in ('complete','failed','cancelled','interrupted'):
                break
            time.sleep(5)
        check('live Atlas agent complete', project['status']=='complete')
        check('GPT skips duplicate YOLO', not project['vision_options']['enabled'])
        systems = current['systems']
        check('one physical synthetic canopy', len(systems)==1)
        for key, expected in [('width',6096),('fascia',304.8),('projection',1828.8)]:
            actual = systems[0].get('dimensions', {}).get(key)
            check('live '+key, actual and abs(actual['value_mm']-expected)/expected < .03)
        checks['live_project'] = pid
        (root/'tmp'/'remote-acceptance-result.json').write_text(json.dumps(current,indent=2),encoding='utf-8')

old = 'http://Canopy-Front-bzBUIKxODNRG-1510403707.us-east-1.elb.amazonaws.com'
response = httpx.get(old, timeout=30, follow_redirects=False)
check('original URL redirects to HTTPS', response.status_code==307 and response.headers['location']==record['public_url']+'/')
(root/'tmp'/'remote-verification.json').write_text(json.dumps(dict(release=record['release'],checks=checks),indent=2))
