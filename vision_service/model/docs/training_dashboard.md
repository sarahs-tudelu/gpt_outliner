# Training Runs Dashboard

The dashboard is a **React** frontend (`dashboard/`) served by a **FastAPI**
backend (`scripts/training_dashboard.py`) for AWS Batch and external RunPod YOLO
training runs: a long-term **progress-over-time** view (best F2 / mAP50 of every
finished run in date order), live job status, a following log tail, per-epoch
metric curves (losses, precision/recall/F1/F2/mAP), the page-merged canopy
detection accuracy of finished runs, side-by-side run comparison, the
input/output artifacts of every run in S3, and two separate spending panels —
AWS (Cost Explorer) and RunPod (actual 30-day billing history plus per-run
receipts/estimates).

Runs are listed **newest-first by creation date** (not by pass/fail status), so
the table reads top-to-bottom as a timeline. A run is discovered by its
`output/` subtree or explicit `<experiment>/runs/<run>/status.json` marker at
any depth under `training/yolo/` — main runs, RunPod runs
under `<experiment>/runpod-runs/<run>/`, and codex's isolated-experiment runs
under `<experiment>/runs/<run>/` — regardless of the exact output layout
(`output/run/…`, `output/metrics/…`, `output/recovery/epochNNN/…`). Post-training
analyses (audits, rerankers, calibrations, diagnostics) write no `output/`
subtree and reusable datasets have only a nested `dataset.zip`, so neither is
mistaken for a run. No configuration is needed; `--experiment-prefix` only adds
roots for runs stored outside `training/yolo/`.

The list and the run detail sit **side by side**: the compact runs list is
metric-focused (status, epochs, best mAP50, best F2) and clicking a run shows
its metrics-at-a-glance strip, accuracy, config, artifacts, curves, and logs in
a sticky inspector beside it — no scrolling down to a panel or across a wide
table. It stacks to one column on narrow screens.

It runs in two ways:

- **Locally** (the default): the FastAPI backend serves the built UI and the
  JSON API on `127.0.0.1`, and the page polls AWS **through that local process
  using your own AWS credentials** — credentials never leave your machine and
  the presigned S3 download links it mints are only reachable from your
  browser. Build the UI once (`cd dashboard && npm install && npm run build`).
- **Hosted on AWS**: the same app deployed as its own small CDK stack
  (`CanopyTrainingDashboardStack`) — one Fargate task (whose image builds the UI
  and runs the FastAPI backend) behind a public ALB, using an ECS task role
  instead of your credentials, protected by HTTP basic auth. See
  [Hosted dashboard](#hosted-dashboard-canopytrainingdashboardstack).

## Prerequisites

- Python 3.12 (`py -3.12 --version`)
- Backend deps: `py -3.12 -m pip install fastapi "uvicorn[standard]" boto3 pyyaml`
- Node 22+ to build the UI once: `cd dashboard && npm install && npm run build`
  (produces `dashboard/dist`, which the backend serves). Re-run after UI edits;
  `npm run dev` proxies `/api` to a locally running backend for hot reload.
- AWS credentials for the account that hosts `CanopyDetectorStack`
  (default profile, `AWS_PROFILE`, or `--profile`), with read access to:

  | Service | Actions used |
  |---|---|
  | CloudFormation | `DescribeStacks` (resolve bucket/queue from stack outputs) |
  | S3 | `ListBucket`, `GetObject` on the artifacts bucket (also presigns downloads) |
  | Batch | `ListJobs`, `DescribeJobs`, `DescribeJobDefinitions` |
  | CloudWatch Logs | `GetLogEvents` on the training log group |
  | Cost Explorer | `ce:GetCostAndUsage` (spending panel; degrades to a notice without it) |
  | Secrets Manager | `GetSecretValue` on `canopy-detector/runpod-api-key` (RunPod panel) |

  The one write-shaped permission is none — the dashboard is read-only.

  The RunPod panel needs the RunPod API key: set `CANOPY_RUNPOD_API_KEY` (or
  `RUNPOD_API_KEY`), or let the dashboard read the
  `canopy-detector/runpod-api-key` secret's `RUNPOD_API_KEY` field. Without a
  key it still shows per-run GPU-hours from the S3 statuses, just no rates,
  balances, or pod list.

## Quick start

```powershell
# build the UI once (re-run after UI changes)
cd dashboard; npm install; npm run build; cd ..
# start the FastAPI backend (serves dashboard/dist + the JSON API)
py -3.12 scripts/training_dashboard.py
```

That resolves the artifacts bucket and training job queue from the
`CanopyDetectorStack` outputs, starts serving on `http://127.0.0.1:8765/`, and
opens your browser. Stop it with `Ctrl+C`. If `dashboard/dist` is missing the
backend still serves the JSON API and prints a hint to build the UI.

Common variations:

```powershell
# non-default AWS setup
py -3.12 scripts/training_dashboard.py --profile work --region us-east-1

# also track codex's isolated experiment runs under a separate prefix
py -3.12 scripts/training_dashboard.py --experiment-prefix experiments/codex

# different port, don't auto-open the browser
py -3.12 scripts/training_dashboard.py --port 9000 --no-browser

# skip the CloudFormation lookup entirely
py -3.12 scripts/training_dashboard.py --bucket MY_BUCKET --job-queue MY_QUEUE
```

| Flag | Default | Meaning |
|---|---|---|
| `--stack-name` | `CanopyDetectorStack` | Stack whose outputs name the bucket/queue |
| `--profile` / `--region` | default creds / `us-east-1` | AWS session |
| `--bucket` / `--job-queue` | from stack outputs | Explicit overrides |
| `--prefix` | `training/yolo` | S3 prefix that holds run folders |
| `--experiment-prefix` | none | Extra run-root prefix to scan (repeatable; also `CANOPY_DASHBOARD_EXPERIMENT_PREFIXES`, comma-separated) |
| `--checkpoint-prefix` | `training/yolo/checkpoints` | Published app checkpoints |
| `--static-dir` | `dashboard/dist` | Built React UI to serve (also `CANOPY_DASHBOARD_STATIC_DIR`) |
| `--max-finished-jobs` | 200 | How many finished Batch jobs to pull per status |
| `--port` / `--host` | 8765 / `127.0.0.1` | Where the server listens |
| `--no-browser` | off | Don't auto-open the page |

## What you're looking at

- **Tiles** — active/queued jobs, tracked runs, best F2 and best mAP50 of the
  latest finished run, and the age of the checkpoint the app is serving (with
  a `PINNED` marker when a manual override is active).
- **Progress over time** — the long-term tracker view: best F2 (or best mAP50,
  toggleable) of every finished run plotted in creation-date order, so you can
  see whether training is actually improving over weeks and months. Hover a
  point for the run name and date.
- **Training runs list** — one compact row per run, merged from AWS Batch and
  S3, **sorted newest-first by creation date** (not by pass/fail status): name,
  status, epoch progress, best mAP50, best F2. Discovered by the `output/`
  subtree rule above, so main runs and every isolated-experiment run appear.
  Click a row to open it in the detail inspector beside the list; tick `⇄` on
  2–4 rows to compare them.
- **Run detail (inspector)** — opens beside the list with a metrics-at-a-glance
  strip (best F2/mAP50, epochs, train time, and page-merged F2/precision/recall
  when available) up top, then accuracy, **evaluation sweeps**, config,
  input/output batches, artifacts, per-epoch curves, and logs.
- **Evaluation sweeps** — for isolated-experiment runs, the confidence/NMS/TTA
  recall-sweep tables from the experiment's `audits/` and `sliding-audits/`
  folders (precision, recall, F2, mAP), joined to the run by checkpoint SHA (or
  the audited `checkpoint_path`). Each table's config is shown and its best-F2
  row is highlighted; very long sweeps are downsampled with a note. These load
  on their own request (`GET /api/run-sweeps`) with a small spinner, so building
  the audit index never delays the core metrics and charts, which appear at
  once. Switching to a new run shows a loading block over the previous run's
  panel until the core detail arrives.
- **Compare runs** — an overlaid per-epoch chart of any canonical metric
  (F2, F1, mAP50, mAP50-95, precision, recall, box loss) plus a side-by-side
  table of status, config, best validation metrics, page-merged accuracy per
  class, train time, and estimated RunPod cost. The best value per metric row
  is bolded. Deep-linkable: `#run=<name>` and `#compare=<a,b>`.
- **Canopy detection accuracy** — when a run uploaded
  `page_merged_evaluation.json`, its selected operating point is shown as a
  per-class table (TP/FP/FN, precision, recall, F1, F2 for canopy-deck,
  hangar-rod, bolt-connection, and overall) with a chip for whether it meets
  the metric floors, plus the **evaluated checkpoint**, the floors, confidence,
  and validation set size. (Two runs that evaluated the same checkpoint show
  identical metrics by design — the evaluated-model line makes that visible
  rather than looking like a stuck table.)
- **Run detail** — submitted config (from the Batch job env, the RunPod
  status, or `args.yaml`), the **input batch** (`dataset.zip` size + S3 URI,
  uploaded base weights), and the **output batch** (`best.pt`, run artifact
  inventory, the published app checkpoint if this run produced it). Artifact
  names are presigned download links; evaluation images (confusion matrix,
  PR/F curves, `results.png`) are shown inline when present.
- **Charts** — training losses and validation precision/recall/F1/F2/mAP per
  epoch, with a hover crosshair (all series at that epoch) and a `table`
  toggle for the exact numbers.
- **Logs** — the run's CloudWatch stream (AWS) or its live `training.log` in
  S3 (RunPod) with a `follow` checkbox; CloudWatch runs get an "open in
  CloudWatch" deep link.
- **Published checkpoints** — the rotating `canopy-yolo-*.pt` set the app
  loads from, with `latest` / `pinned` badges.
- **AWS spending** — Cost Explorer data for the whole account: month-to-date,
  GPU-compute month-to-date, last month, and a stacked daily chart (with a
  `table` toggle) split into **GPU compute** (accelerated EC2 instance-hours —
  the Batch training jobs plus the YOLO GPU worker), **other compute** (EC2,
  ECS/Fargate, Batch, Lambda), **storage & DB** (S3, DynamoDB, ECR), and
  **network & other** (everything else: ALB, NAT, VPC, CloudWatch, …), plus
  the top services over the window. Costs are unblended and account-wide, and
  Cost Explorer data lags up to ~24 h.
- **RunPod spending** — a separate panel with actual 30-day billing history for
  Pods, Serverless endpoints, and network volumes; account balance/current burn;
  expected per-run compute from durable S3 cost receipts (then recorded
  duration × rate); actual billed hours/cost for each run's Pod; and the gap
  between recorded run compute and Pod billing, which exposes idle or post-run
  charges. It also lists Serverless endpoint billing by endpoint name and live
  Pod session estimates.

## Live behavior

While a job is running the page keeps itself current — no manual refreshing:

| What | Cadence |
|---|---|
| Runs table, tiles, checkpoints | every 10 s |
| Selected run detail + metrics | every 15 s |
| Log tail (running job) | every 3 s |
| AWS spending | page load, then every 6 h (or the `refresh` button) |
| RunPod spending | page load, then every 30 s (or the `refresh` button) |

The spending cadence is deliberate: every Cost Explorer refresh is two
metered API requests (about $0.01 each), so the server caches the report
hard and only the button or the 6-hour timer hits the API.

Per-epoch metrics for a **running** job are parsed live out of the Ultralytics
log lines, so the loss/mAP curves grow epoch by epoch during training. Once the
run uploads its artifacts, the charts switch to `results.csv` from S3 (the
detail panel says which source it used).

### RunPod runs

The reusable tools in `scripts/runpod_training/` make an external RunPod run
look like an AWS run to the dashboard. `prepare.py` creates the S3 status record
and presigned upload map; `train.py` publishes per-epoch precision, recall, F1,
and F2; and `supervisor.py` streams the training log, preserves final metrics,
uploads artifacts, and requests a pod stop after either success or failure.
See `scripts/runpod_training/README.md` for the staging and launch commands.

When a RunPod run never uploads a `results.csv`, the runs table and the
progress-over-time trend read its best (or latest) F2/mAP50 from the metrics in
its `runpod_status.json` — already loaded during discovery, so no extra reads —
which is how isolated experiment runs still show up with metrics.

Two data-source facts explain everything else you'll see:

- **AWS Batch forgets jobs ~7 days after they finish.** S3 is the durable
  record, so the dashboard merges both. Runs that only exist in S3 show as
  `Completed (S3)` (output present) or `Expired` (dataset uploaded, no output —
  the job failed or was cancelled and its Batch history is gone). Logs share
  the same 1-week retention, so old runs may show "no log stream".
- **The training queue is ephemeral.** The Batch GPU stack only exists while
  the CDK stack is deployed with `-c enableYoloTrainingBatch=true`. When it is
  torn down, the dashboard shows an amber note and serves S3 history; it
  re-detects the queue automatically after the next deploy (no restart needed).

## Remote access

The local server binds `127.0.0.1` on purpose. Don't bind `--host 0.0.0.0` on
a shared network — anyone who can reach the port gets your run logs and
working presigned S3 links. For anything shared, use the hosted stack below
(it adds basic auth), or an SSH tunnel:
`ssh -L 8765:127.0.0.1:8765 <your-machine>`.

## Hosted dashboard (CanopyTrainingDashboardStack)

The same script runs as a deployed service for the team. It is a separate CDK
stack from the app on purpose: deploying it never rebuilds or redeploys the
app images, and it reads `CanopyDetectorStack`'s outputs at runtime exactly
like the local dashboard does.

What the stack creates (`infra/lib/training-dashboard-stack.ts`,
image `workers/dashboard/Dockerfile`):

- one Fargate task (0.25 vCPU / 512 MB) in the **app VPC's public subnets**
  (the account's VPC quota is fully used, and this avoids paying NAT hours;
  only the ALB accepts inbound traffic)
- an internet-facing ALB with health check on `/health`
- an IAM task role with the same read-only permissions as the table above
  (S3 read is limited to the artifacts bucket, CloudFormation to the app
  stack) plus `ce:GetCostAndUsage` and read access to the
  `canopy-detector/runpod-api-key` secret for the RunPod panel
- a Secrets Manager secret holding the HTTP basic-auth password; the
  container gets it as `CANOPY_DASHBOARD_PASSWORD` and requires
  `canopy:<password>` on every route except `/health`

Deploy / update it (the artifacts bucket name parameterizes the IAM grant —
it's the `ArtifactsBucketName` output of the app stack):

```powershell
cd infra
$bucket = aws cloudformation describe-stacks --stack-name CanopyDetectorStack `
  --query "Stacks[0].Outputs[?OutputKey=='ArtifactsBucketName'].OutputValue" --output text
$vpcId = aws ec2 describe-vpcs --filters "Name=tag:Name,Values=CanopyDetectorStack/Vpc" `
  --query "Vpcs[0].VpcId" --output text
npx cdk deploy CanopyTrainingDashboardStack -c enableTrainingDashboard=true `
  -c dashboardArtifactsBucket=$bucket -c dashboardVpcId=$vpcId --require-approval never
```

The stack outputs `DashboardUrl`, the user name (`canopy`), and a
`DashboardPasswordCommand` you run to fetch the password. To take it down, run
`npx cdk destroy CanopyTrainingDashboardStack` with the same `-c` flags.

Things to know:

- **Auth is HTTP basic over plain HTTP** (the ALB has no certificate, same as
  the app's ALBs). Treat the password as a shared team credential, not a
  secret that protects anything beyond the dashboard's read-only view.
- The spending panel shows **whole-account** costs to anyone with the
  password.
- Idle cost is roughly $25–30/month (ALB ≈ $16, Fargate ≈ $9, plus pennies of
  Secrets Manager/logs). Destroy it between training pushes if that matters.
- `CANOPY_DASHBOARD_USER` / `CANOPY_DASHBOARD_PASSWORD` also work for a local
  run if you ever want auth there; unset means no auth (the local default).

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `Could not resolve the artifacts bucket` at startup | No AWS credentials, wrong account/region, or the stack isn't deployed. Pass `--profile`/`--region`, or `--bucket` directly. |
| Red banner "AWS refresh failed … retrying" | Credentials expired mid-session (SSO/MFA). The page keeps the last good data and recovers once credentials work again. |
| Amber note "queue is not deployed" | Normal when the training stack is torn down. S3 history still works. |
| Run shows `Expired`, no metrics/logs | The job left no output in S3 and Batch/CloudWatch have aged it out. Only `dataset.zip` remains. |
| "No log stream for this run" | Same 1-week CloudWatch retention, or the job never started a container. |
| Port already in use | `--port 8790` (any free port). |
| First page load takes a couple of seconds | Initial S3 listing + `results.csv` fetches; they're cached (by ETag) afterwards. |
| "Cost data unavailable: AccessDenied…" | The credentials lack `ce:GetCostAndUsage` (everything else still works). |
| "Cost data unavailable: DataUnavailableException" | Cost Explorer was never enabled in the account — open the Cost Explorer console once to activate it. |
| Spending numbers look ~a day behind | Normal: Cost Explorer data lags up to ~24 h; today's bar is a partial estimate. |
| RunPod panel says "no API key" | Set `CANOPY_RUNPOD_API_KEY`, or grant the credentials `secretsmanager:GetSecretValue` on `canopy-detector/runpod-api-key`. |
| RunPod run shows GPU-hours but no expected cost | Neither its S3 receipt/status nor the live Pod record contains a rate; actual Pod billing can still appear from billing history. |
| A run's accuracy card is missing | That run never uploaded `page_merged_evaluation.json` (AWS Batch runs and older RunPod runs don't produce it). |

## How new weights reach the inference app

You don't ship weights by hand. The path from a finished training run to the
deployed app is automatic:

1. **Publish (training side).** When an AWS Batch training job finishes,
   `workers/training/train_yolo_aws.py` uploads the run's `best.pt` to the
   run's output prefix **and** publishes it as an app checkpoint:
   `training/yolo/checkpoints/canopy-yolo-<timestamp>.pt`, updates
   `latest.pt` + `latest.json`, and prunes to the newest 3 (a pinned
   checkpoint is never pruned).
2. **Load (inference side).** Services with `CANOPY_YOLO_REMOTE_ENABLED=true`
   (the deployed API and geometry worker are, via CDK) keep their local
   weights in sync with S3:
   - the geometry worker force-refreshes at startup and re-checks every
     `CANOPY_YOLO_CHECKPOINT_REFRESH_SECONDS` (60 s) in its poll loop;
   - the API warms the weights at startup and every YOLO job re-checks
     (TTL-gated) right before inference;
   - a new checkpoint is detected by ETag, downloaded next to
     `CANOPY_YOLO_MODEL_PATH` atomically, and the **next job uses it** — the
     model is loaded from that path per job, so no restart is needed.
   A failed refresh is logged as a job warning and the job proceeds on the
   weights already on disk.
3. **Pin / unpin (optional).** By default everything follows `latest`. To hold
   the app on a known-good checkpoint while you keep training:

   ```powershell
   # inspect what's available and what's active
   curl http://API_HOST/model-weights

   # pin
   curl -X POST http://API_HOST/model-weights/select -H "Content-Type: application/json" `
     -d '{"mode":"pinned","key":"training/yolo/checkpoints/canopy-yolo-2026-07-10_15-53-16Z.pt"}'

   # back to auto-latest
   curl -X POST http://API_HOST/model-weights/select -H "Content-Type: application/json" -d '{"mode":"auto_latest"}'
   ```

   Selection applies to the API immediately and to the worker within one
   refresh interval (≤60 s). The dashboard's checkpoint list shows the
   `pinned` badge while an override is active.

Environment variables that control the loading side:

| Variable | Default | Meaning |
|---|---|---|
| `CANOPY_YOLO_REMOTE_ENABLED` | `false` | Turn automatic S3 weight sync on |
| `CANOPY_YOLO_CHECKPOINT_BUCKET` | falls back to `CANOPY_S3_BUCKET` | Bucket holding checkpoints |
| `CANOPY_YOLO_CHECKPOINT_PREFIX` | `training/yolo/checkpoints` | Checkpoint prefix |
| `CANOPY_YOLO_CHECKPOINT_REFRESH_SECONDS` | `60` | Re-check interval |
| `CANOPY_YOLO_MODEL_PATH` | `model/weights/canopy-yolo.pt` | Where weights land locally |
| `CANOPY_YOLO_CHECKPOINT_LATEST_KEY` | unset | Hard-pin to one key via env (skips manifests) |

To get the same auto-loading behavior in local development:

```powershell
$env:CANOPY_YOLO_ENABLED="true"
$env:CANOPY_YOLO_REMOTE_ENABLED="true"
$env:CANOPY_YOLO_CHECKPOINT_BUCKET="YOUR_ARTIFACTS_BUCKET"
uvicorn app.main:app --app-dir backend
```

The backend pulls the latest published checkpoint at startup and before YOLO
jobs, exactly like the deployed services.
