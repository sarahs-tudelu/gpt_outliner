# Remote Canopy Atlas

The former Canopy Detector frontend is now the Atlas workspace:

- HTTPS: https://d2p1hr1gk9ihek.cloudfront.net
- Original address: http://Canopy-Front-bzBUIKxODNRG-1510403707.us-east-1.elb.amazonaws.com (redirects to HTTPS)
- AWS: `CanopyDetectorStack`, account `260448775649`, `us-east-1`. Only its frontend ECS service is replaced. The existing vision API and geometry worker remain upstream services.

## Access

Direct browser uploads use a separate workspace password. Google authentication is not involved. Sign-in creates a Secure, HttpOnly, SameSite=Strict cookie lasting 12 hours. This is a shared workspace, not separate accounts or tenant isolation. Local mode remains loopback-only with no sign-in.

Retrieve only the browser password in an authorized PowerShell terminal:

```powershell
(aws secretsmanager get-secret-value --secret-id canopy-atlas/service --region us-east-1 --query SecretString --output text | ConvertFrom-Json).web_password
```

It prints in that terminal. Do not paste the whole secret into logs or the browser. The same secret contains `builder_token` and `vision_token` for server-to-server requests, plus session/origin secrets. ECS injects credentials; none are packaged in the image. OpenAI credentials are loaded from `playwright/openai` by the ECS task role.

The HTTP origin redirects requests except health checks. CloudFront supplies a private origin header and forwards cookies, authorization, queries and request bodies with caching disabled. Clients must use HTTPS directly for uploads and tokens. Password sessions authorize workspace endpoints, but do not authorize service-only GPT/YOLO endpoints.

## Processing contracts

All processing API calls use `Authorization: Bearer <service token>`.

| Purpose | Endpoint | Behavior |
| --- | --- | --- |
| Native Atlas upload | `POST /api/projects` | Starts Sol automatically after indexing; YOLO disabled unless `vision_enabled=true`. Use multipart `auto_analyze=false` for indexing only. |
| GPT upload | `POST /api/gpt/extractions` | Multipart `file`, optional `project_type`; starts Atlas unless `browser_audit_on_upload=false`. Always disables YOLO. |
| GPT state | `GET /api/gpt/extractions/{atlas_id}` | Returns compatible drawing, audit, canopy and measurement state. |
| Start/retry GPT audit | `POST /api/gpt/extractions/{atlas_id}/browser-audit` | Runs the same Atlas pipeline; `/browser-audit/start` is an alias. |
| Audit progress / stop | `GET .../browser-audit`, `GET .../browser-audit/live`, `POST .../browser-audit/stop` | Existing integration contracts. |
| Builder reading | `POST /api/gpt/questions/stream` | Newline-delimited events; Builder owns the chat UI. |
| YOLO facade | `/api/yolo/jobs`, `/api/yolo/documents`, `/api/yolo/model-weights` | Streams permitted job, document, model-catalog and result operations to the configured remote vision backend. |
| Compatibility | `/api/tudelu`, `/api/vectrim` | Same Atlas extraction/audit contract. Tudelu defaults to Sol only; VECTRIM defaults to YOLO before Sol. Explicit `vision_enabled` overrides are supported. |

Upload an original PDF and keep the returned **Atlas** ID. An extraction ID from another service is not interchangeable. Existing production VECTRIM and Chaim caller configuration is not rewritten by deploying this service. Configure their server-side GPT base URL to `<HTTPS origin>/api/gpt`; configure a VECTRIM YOLO client to `<HTTPS origin>/api/yolo` with its service token when migrating that caller.

Native Atlas uploads preselect Sol and start the takeoff after indexing. The optional vision-model picker calls VECTRIM only when vision is selected, with legacy GPT audit disabled. GPT-only clients cannot inadvertently invoke YOLO. The facade does not expose training, corrections, or global model selection. No local YOLO/GPU runtime, legacy chat application, or duplicate GPT audit engine is included in this image.

The current YOLO upstream is `https://autobidder.tudelu.com/atlas-yolo`, a restricted inference route in VECTRIM's Caddy frontend. It validates the existing VECTRIM service token through `/api/vectrim/auth/automation-session`, allows only the job/document/model routes, and strips the token before forwarding to its internal vision container. The original `/canopy-api` and owner pages retain their Google owner checks. `CANOPY_YOLO_API_TOKEN` is injected from `vision_token`. The bridge was deployed as `tudelu-vectrim-web:atlas-yolo-20261110`; its source change is `tudelu-bidding-agent/deploy/digitalocean/Caddyfile`, with a server backup and Compose override in `/srv/vectrim/deploy-backups/atlas-yolo-20261110`. The backend and model-worker images are unchanged.

## Storage and rollout

The task runs one uvicorn worker with an encrypted EFS access point mounted at `/data`. SQLite uses DELETE journaling rather than WAL across NFS. Keep ECS desired count at one and deployment minimum healthy percent 0 / maximum percent 100 so writers never overlap. Availability-zone rebalancing is disabled for this single-task service. Large PDFs stream to disk without an application size/page cap; remote indexing runs after the upload response. Network and upstream service limits still apply.

The Atlas task has 2 vCPU and 4 GiB memory for scanned sets. MuPDF and OCR run in separate cancellable child processes, with one indexing job and up to two view operations at a time. The web process alone commits page progress to the ledger, serializing its SQLite connections to prevent NFS lock contention. Source geometry is saved before OCR so sheets remain viewable while indexing runs. Cancelling a job or shutting down the server terminates its PDF child process.

The deployment record is `tmp/atlas-aws-deployment.json` (no secret values). It records the immutable image, CodeBuild ID, distribution, EFS, task revision, original task and original target health settings. Preserve it for later releases and recovery.

1. Run `python -m pytest -q`.
2. `python deploy/prepare_aws.py` creates/reuses the named access and storage resources. Inspect the saved target record before a release.
3. `python deploy/build_aws.py` packages only the Atlas runtime, starts an isolated CodeBuild job and records its image tag. It does not replace the CodeBuild project's normal source.
4. For the initial migration only, `python deploy/upload_workspace.py` snapshots the SQLite ledger and original drawings, uploads checksummed objects and records the prefix. Stop active analyses before snapshotting. EFS bootstrap imports only when the database is absent; it verifies every file and writes the database last. It never resets an established remote workspace.
5. After the build succeeds and CloudFront is deployed, `python deploy/rollout_aws.py` rolls the existing frontend service. Wait for ECS steady state, verify the exact health release, sign-in, source rendering, APIs and persistence.

EFS backups are enabled. Deployment rollback is configured in ECS. For explicit rollback, restore the recorded original task definition and target group's recorded health settings; preserve EFS and the workspace snapshot. Returning to the old frontend does not convert new Atlas projects into legacy records. Do not delete the upstream vision service/model assets: VECTRIM still uses them.

`python deploy/verify_remote.py` checks authentication, the migrated fixture, source rendering, credentials and API access without inference. Add `--live` to run a new synthetic three-page fixture through the deployed GPT endpoint and verify its dimensions. This consumes model tokens. Results are written without secrets to `tmp/remote-verification.json` and `tmp/remote-acceptance-result.json`.
