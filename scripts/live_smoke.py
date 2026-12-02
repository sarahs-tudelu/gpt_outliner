"""Authorized paid integration smoke test, using real models and a synthetic PDF."""
import asyncio
import hashlib
import json
import shutil
from pathlib import Path

from canopy.config import settings
from canopy.db import Ledger
from canopy.pdf import index_pdf
from canopy.pipeline import Pipeline
from create_demo import create


async def main():
    root=Path(__file__).resolve().parents[1]
    source=create(root/'examples'/'canopy-demo.pdf')
    db=Ledger(settings.data)
    project=db.create('Synthetic acceptance drawing.pdf',hashlib.sha256(source.read_bytes()).hexdigest())
    folder=db.root/project['id'];folder.mkdir()
    shutil.copy2(source,folder/'source.pdf')
    pages=index_pdf(source)
    for page in pages:db.put('pages',project['id'],page['number'],page)
    db.update(project['id'],status='ready',page_count=len(pages))
    print(json.dumps(dict(project_id=project['id'],sheets=[dict(page=p['number'],code=p['sheet_code'],architectural=p['architectural']) for p in pages])),flush=True)
    pipeline=Pipeline(db,project['id'])
    task=asyncio.create_task(pipeline.run())
    last=''
    while not task.done():
        stage=db.project(project['id'])['stage']
        if stage!=last:print(stage,flush=True);last=stage
        await asyncio.wait({task},timeout=5)
    await task
    systems=db.rows('systems',project['id'])
    result=dict(project=db.project(project['id']),systems=[dict(id=s['id'],name=s['name'],status=s['review_status'],
        values_mm={k:v['value_mm'] if v else None for k,v in s.get('dimensions',{}).items()},issues=s.get('issues')) for s in systems],
        usage=[e.get('usage') for e in db.events(project['id']) if e['kind']=='usage'])
    (folder/'smoke-result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)
    assert result['project']['status']=='complete', 'Analysis failed'
    assert len(systems)==1, f'Expected one physical canopy, found {len(systems)}'
    for key,expected in [('width',6096),('fascia',304.8),('projection',1828.8)]:
        actual=systems[0].get('dimensions',{}).get(key)
        assert actual is not None and abs(actual['value_mm']-expected)/expected<.03, f'{key} missing or inaccurate'
    print('LIVE SMOKE PASSED',flush=True)


if __name__=='__main__':
    asyncio.run(main())
