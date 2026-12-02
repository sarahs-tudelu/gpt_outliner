"""Prepare the existing Canopy frontend for Atlas, without rolling its service.

No secret values are printed or included in the source archive. Reruns reuse
named resources and the saved deployment record. The original task is retained.
"""
import json
import secrets
import time
from pathlib import Path
import boto3
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT/'tmp/atlas-aws-deployment.json'
REGION = 'us-east-1'
session = boto3.Session(region_name=REGION)
cf, ecs, ec2, iam, sm, efs, edge = [session.client(n) for n in ('cloudformation','ecs','ec2','iam','secretsmanager','efs','cloudfront')]
resources = cf.list_stack_resources(StackName='CanopyDetectorStack')['StackResourceSummaries']
cluster = next(r['PhysicalResourceId'] for r in resources if r['ResourceType']=='AWS::ECS::Cluster')
service = next(r['PhysicalResourceId'] for r in resources if r['ResourceType']=='AWS::ECS::Service' and r['LogicalResourceId'].startswith('Frontend'))
current = ecs.describe_services(cluster=cluster, services=[service])['services'][0]
task = ecs.describe_task_definition(taskDefinition=current['taskDefinition'])['taskDefinition']
record = json.loads(RECORD.read_text()) if RECORD.exists() else dict(cluster=cluster,service=service,previous_task=current['taskDefinition'])
def save():
    RECORD.parent.mkdir(exist_ok=True)
    RECORD.write_text(json.dumps(record,indent=2))
save()
frontend = ROOT.parent/'tudelu-system/tudelu-frontend'
local = dotenv_values(frontend/'.env.local')
try:
    credential = sm.get_secret_value(SecretId='canopy-atlas/service')
    values = json.loads(credential['SecretString']); secret_arn = credential['ARN']
except sm.exceptions.ResourceNotFoundException:
    values = dict(builder_token=json.loads((frontend/'.local-run/canopy-atlas/service.private.json').read_text(encoding='utf-8-sig'))['token'],
        vision_token=local['VECTRIM_SERVICE_TOKEN'],web_password=secrets.token_urlsafe(24),
        session_secret=secrets.token_urlsafe(48),origin_secret=secrets.token_urlsafe(48))
    secret_arn = sm.create_secret(Name='canopy-atlas/service',Description='Canopy Atlas service and password access',
        SecretString=json.dumps(values))['ARN']
record['secret_arn']=secret_arn;save()
net=current['networkConfiguration']['awsvpcConfiguration'];subnets=ec2.describe_subnets(SubnetIds=net['subnets'])['Subnets']
vpc=subnets[0]['VpcId']
if not record.get('efs_id'):
    result=efs.create_file_system(CreationToken='canopy-atlas-workspace-v1',Encrypted=True,
        Tags=[dict(Key='Name',Value='canopy-atlas-workspace')])
    record['efs_id']=result['FileSystemId'];record['efs_arn']=result['FileSystemArn'];save()
filesystem=record['efs_id']
if not record.get('efs_security_group'):
    existing=ec2.describe_security_groups(Filters=[dict(Name='group-name',Values=['canopy-atlas-efs']),dict(Name='vpc-id',Values=[vpc])])['SecurityGroups']
    group=existing[0]['GroupId'] if existing else ec2.create_security_group(GroupName='canopy-atlas-efs',Description='NFS from the Canopy Atlas task only',VpcId=vpc)['GroupId']
    record['efs_security_group']=group;save()
    try:
        ec2.authorize_security_group_ingress(GroupId=group,IpPermissions=[dict(IpProtocol='tcp',FromPort=2049,ToPort=2049,
            UserIdGroupPairs=[dict(GroupId=sg) for sg in net['securityGroups']])])
    except ec2.exceptions.ClientError as exc:
        if exc.response['Error']['Code']!='InvalidPermission.Duplicate':raise
if efs.describe_file_systems(FileSystemId=filesystem)['FileSystems'][0]['LifeCycleState']!='available':
    print('EFS is being created; run this script again in a few seconds.');raise SystemExit(0)
targets=efs.describe_mount_targets(FileSystemId=filesystem)['MountTargets']
for subnet in subnets:
    if not any(m['AvailabilityZoneId']==subnet['AvailabilityZoneId'] for m in targets):
        efs.create_mount_target(FileSystemId=filesystem,SubnetId=subnet['SubnetId'],SecurityGroups=[record['efs_security_group']])
if not record.get('efs_access_point'):
    point=efs.create_access_point(ClientToken='canopy-atlas-workspace-v1',FileSystemId=filesystem,
        PosixUser=dict(Uid=1000,Gid=1000),RootDirectory=dict(Path='/atlas',CreationInfo=dict(OwnerUid=1000,OwnerGid=1000,Permissions='0700')))
    record['efs_access_point']=point['AccessPointId'];save()
efs.put_backup_policy(FileSystemId=filesystem,BackupPolicy=dict(Status='ENABLED'))
task_role=task['taskRoleArn'].split('/')[-1];execution_role=task['executionRoleArn'].split('/')[-1]
openai_arn=sm.describe_secret(SecretId='playwright/openai')['ARN']
iam.put_role_policy(RoleName=task_role,PolicyName='CanopyAtlasRuntime',PolicyDocument=json.dumps(dict(Version='2012-10-17',Statement=[
    dict(Effect='Allow',Action=['secretsmanager:GetSecretValue'],Resource=[openai_arn]),
    dict(Effect='Allow',Action=['elasticfilesystem:ClientMount','elasticfilesystem:ClientWrite'],Resource=[record['efs_arn']])
])))
iam.put_role_policy(RoleName=execution_role,PolicyName='CanopyAtlasServiceSecrets',PolicyDocument=json.dumps(dict(Version='2012-10-17',Statement=[
    dict(Effect='Allow',Action=['secretsmanager:GetSecretValue'],Resource=[secret_arn])
])))
if not record.get('distribution_id'):
    host='Canopy-Front-bzBUIKxODNRG-1510403707.us-east-1.elb.amazonaws.com'
    result=edge.create_distribution(DistributionConfig=dict(CallerReference='canopy-atlas-front-v1',Comment='Canopy Atlas secure frontend and processing API',
        Enabled=True,PriceClass='PriceClass_100',HttpVersion='http2',IsIPV6Enabled=True,
        Origins=dict(Quantity=1,Items=[dict(Id='canopy-atlas-alb',DomainName=host,
            CustomHeaders=dict(Quantity=1,Items=[dict(HeaderName='X-Atlas-Origin',HeaderValue=values['origin_secret'])]),
            CustomOriginConfig=dict(HTTPPort=80,HTTPSPort=443,OriginProtocolPolicy='http-only',OriginSslProtocols=dict(Quantity=1,Items=['TLSv1.2']),
                OriginReadTimeout=60,OriginKeepaliveTimeout=5))]),
        DefaultCacheBehavior=dict(TargetOriginId='canopy-atlas-alb',ViewerProtocolPolicy='redirect-to-https',TrustedSigners=dict(Enabled=False,Quantity=0),
            AllowedMethods=dict(Quantity=7,Items=['GET','HEAD','OPTIONS','PUT','PATCH','POST','DELETE'],CachedMethods=dict(Quantity=2,Items=['GET','HEAD'])),
            ForwardedValues=dict(QueryString=True,Cookies=dict(Forward='all'),Headers=dict(Quantity=1,Items=['*']),QueryStringCacheKeys=dict(Quantity=0)),
            MinTTL=0,DefaultTTL=0,MaxTTL=0,Compress=False),
        ViewerCertificate=dict(CloudFrontDefaultCertificate=True)))['Distribution']
    record.update(distribution_id=result['Id'],public_url='https://'+result['DomainName']);save()
print(json.dumps({k:record[k] for k in ['service','previous_task','efs_id','public_url','distribution_id']},indent=2))
