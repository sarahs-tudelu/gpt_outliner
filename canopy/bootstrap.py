"""Import a deployment snapshot once, then serve the persistent Atlas workspace."""
import hashlib
import json
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4
import boto3


def restore():
    root=Path(os.getenv('CANOPY_DATA_DIR','/data')).resolve()
    bucket,prefix=os.getenv('CANOPY_MIGRATION_BUCKET'),os.getenv('CANOPY_MIGRATION_PREFIX')
    root.mkdir(parents=True,exist_ok=True)
    if (root/'ledger.sqlite3').exists() or not bucket or not prefix:
        return
    client=boto3.client('s3')
    manifest=json.loads(client.get_object(Bucket=bucket,Key=prefix+'/manifest.json')['Body'].read())
    def download(item):
        target=(root/item['path']).resolve()
        if not target.is_relative_to(root) or target==root:
            raise ValueError('Invalid workspace snapshot path')
        target.parent.mkdir(parents=True,exist_ok=True)
        temp=target.with_name(target.name+'.'+uuid4().hex+'.part')
        try:
            client.download_file(bucket,prefix+'/'+item['path'],str(temp))
            digest=hashlib.sha256()
            with temp.open('rb') as stream:
                for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
            if digest.hexdigest()!=item['sha256']:
                raise ValueError('Workspace snapshot checksum did not match')
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download,[f for f in manifest['files'] if f['path']!='ledger.sqlite3']))
    download(next(f for f in manifest['files'] if f['path']=='ledger.sqlite3'))
    print('Existing Canopy Atlas drawings and ledger restored.',flush=True)


if __name__=='__main__':
    restore()
    os.execvp('uvicorn',['uvicorn','canopy.app:app','--host','0.0.0.0','--port','80','--workers','1','--proxy-headers'])
