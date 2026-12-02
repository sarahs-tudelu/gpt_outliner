"""Snapshot the existing ledger and source files for the first EFS boot only."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib,json,sqlite3,urllib.request
import boto3

root=Path(__file__).resolve().parents[1];record_path=root/'tmp/atlas-aws-deployment.json'
record=json.loads(record_path.read_text());health=json.load(urllib.request.urlopen('http://127.0.0.1:8770/api/health'))
if health['active_jobs']:raise SystemExit('An Atlas job is active. Wait before snapshotting.')
folder=root/'tmp'/record['release'];database=folder/'ledger.sqlite3'
with sqlite3.connect(root/'data/ledger.sqlite3') as source,sqlite3.connect(database) as dest:
    source.backup(dest);dest.execute('PRAGMA journal_mode=DELETE')
bucket='tudelu-codebuild-source-260448775649-use1';prefix='canopy-atlas/'+record['release']+'/workspace'
client=boto3.client('s3',region_name='us-east-1')
files=[(p,p.relative_to(root/'data').as_posix()) for p in (root/'data').rglob('*') if p.is_file()
       and p.suffix not in ('.png','.part') and not p.name.startswith('ledger.sqlite3') and not p.name.startswith('upload-')]
files.append((database,'ledger.sqlite3'))
def upload(pair):
    p,key=pair;digest=hashlib.sha256()
    with p.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
    client.upload_file(str(p),bucket,prefix+'/'+key,ExtraArgs={'ServerSideEncryption':'AES256'})
    return dict(path=key,sha256=digest.hexdigest(),bytes=p.stat().st_size)
manifest=[]
with ThreadPoolExecutor(max_workers=4) as pool:
    for future in as_completed([pool.submit(upload,pair) for pair in files]):
        manifest.append(future.result())
        if len(manifest)%20==0:print(f'{len(manifest)}/{len(files)} workspace files uploaded',flush=True)
client.put_object(Bucket=bucket,Key=prefix+'/manifest.json',Body=json.dumps(dict(files=manifest)).encode(),ServerSideEncryption='AES256')
record.update(migration_bucket=bucket,migration_prefix=prefix,migration_files=len(manifest),migration_bytes=sum(f['bytes'] for f in manifest))
record_path.write_text(json.dumps(record,indent=2))
print(f'Uploaded {len(manifest)} files with checksums; {record["migration_bytes"]//1024//1024} MB.',flush=True)
