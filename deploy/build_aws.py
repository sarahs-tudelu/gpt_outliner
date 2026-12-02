"""Build an immutable Atlas image using an isolated CodeBuild source override."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,zipfile
import boto3

root=Path(__file__).resolve().parents[1]
record_path=root/'tmp/atlas-aws-deployment.json'
record=json.loads(record_path.read_text())
files=[p for p in (root/'canopy').rglob('*') if p.is_file() and '__pycache__' not in str(p) and p.suffix!='.pyc']
files += [root/n for n in ['Dockerfile','pyproject.toml','README.md']]
manifest={p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
digest=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
tag='atlas-'+datetime.now(timezone.utc).strftime('%Y%m%d-%H%M')+'-'+digest[:10]
folder=root/'tmp'/tag;folder.mkdir()
(folder/'source-manifest.json').write_text(json.dumps(manifest,indent=2))
archive=folder/'source.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in files:z.write(p,p.relative_to(root).as_posix())
    z.write(root/'deploy/buildspec.yml','buildspec.yml')
session=boto3.Session(region_name='us-east-1')
bucket='tudelu-codebuild-source-260448775649-use1';key='canopy-atlas/'+tag+'/source.zip'
session.client('s3').upload_file(str(archive),bucket,key,ExtraArgs={'ServerSideEncryption':'AES256'})
repo='cdk-canopy-container-assets-260448775649-us-east-1'
session.client('iam').put_role_policy(RoleName='TudeluCodeBuildRole',PolicyName='CanopyAtlasImageBuild',
    PolicyDocument=json.dumps(dict(Version='2012-10-17',Statement=[dict(Effect='Allow',Action=[
        'ecr:BatchCheckLayerAvailability','ecr:CompleteLayerUpload','ecr:InitiateLayerUpload','ecr:PutImage','ecr:UploadLayerPart',
        'ecr:BatchGetImage','ecr:GetDownloadUrlForLayer'],Resource='arn:aws:ecr:us-east-1:260448775649:repository/'+repo)])))
build=session.client('codebuild').start_build(projectName='tudelu-playwright-control-center-backend',
    sourceTypeOverride='S3',sourceLocationOverride=bucket+'/'+key,
    environmentVariablesOverride=[dict(name='ECR_REPO',value=repo,type='PLAINTEXT'),dict(name='IMAGE_TAG',value=tag,type='PLAINTEXT')])['build']
record.update(release=tag,source_digest=digest,source_archive=str(archive),build_id=build['id'],image='260448775649.dkr.ecr.us-east-1.amazonaws.com/'+repo+':'+tag)
record_path.write_text(json.dumps(record,indent=2))
print(json.dumps({k:record[k] for k in ['release','source_digest','build_id']},indent=2))
