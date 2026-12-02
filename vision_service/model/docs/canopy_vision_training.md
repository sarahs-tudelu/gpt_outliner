# Canopy Vision Model Training

This project supports a trainable one-class YOLO detection path for canopy detection.
Use it when deterministic geometry highlights labels, notes, or generic wall
bands instead of the actual hanger-rod canopy structure.

## Classes

Train one class:

- `canopy`

Each label should be one rectangle around the full visible canopy assembly, not
separate labels for decks, hanger rods, bolts, or side/front view components.

## 1. Export PDFs To Labeling Images

Put training PDFs in a folder, then render raw pages:

```powershell
py -3.12 scripts/export_labeling_pages.py --input-dir sample_data --output-dir data/canopy_yolo --dpi 300
```

This creates:

- `data/canopy_yolo/images/unlabeled/*.png`
- `data/canopy_yolo/source_manifest.json`

The exporter renders raw pages and records each image's source PDF and page.
Training image names sanitize spaces and punctuation, so use the source map
instead of guessing the original PDF name from the PNG:

```powershell
py -3.12 scripts/build_training_source_map.py
py -3.12 scripts/verify_training_pdf_alignment.py --allow-standalone-train
```

This writes `data/training/source_map.csv` and `source_map.json` with the exact
PDF and page behind each image. The alignment check renders each mapped page,
verifies the PNG canvas at the recorded DPI, checks visual correlation, and
rejects duplicate PDF pages or duplicate PNG content. AWS training submissions
run this check automatically whenever the dataset contains `source_map.json`.
Generated examples may be included only in `train` by passing
`--allow-standalone-train`; validation and test records must remain mapped to PDFs.

For reviewed preprocessing crops, masks, overlays, and cleanup reports, use the
conservative `drawing_preprocess` CLI:

```powershell
py -3.12 -m drawing_preprocess process INPUT.pdf --out out/preprocess --dpi 300 --config examples/rfb_default.yml
```

Use 300 DPI for the source dataset so small rods and thin canopy edges remain
readable. For full-sheet drawings, use the tiled dataset workflow below rather
than relying on a full page reduced to `imgsz=1280`.

### Build overlapping tiles

Build the derived dataset only after the source map and PDF alignment checks
pass:

```powershell
py -3.12 scripts/build_yolo_tiled_dataset.py --dataset-dir data/training --output-dir data/training_tiled
```

The default 2560 px tiles overlap by 25%. A label is projected into a tile only
when at least 90% of its box remains visible. Tiles containing a substantial
but incomplete label are excluded from the training/evaluation manifests so
the visible fragment is not learned as background. `train.txt` contains every
full training page, every positive tile, and a deterministic 2:1 sample of
negative tiles; `train_all.txt` retains all clean tiles. Validation and test
manifests use tiles at the inference scale, while `val_full.txt` and
`test_full.txt` retain page-level views.

`data/training_tiled/tile_manifest.json` records the source image hash, exact
source PDF, page, DPI, source dimensions, and pixel crop window for every view.
Adding the crop offset and then applying the recorded DPI maps any tiled label
or prediction back onto the original PDF rendering.

## 2. Label The Images

Use CVAT, Roboflow, Label Studio, or another annotation tool that exports YOLO
detection labels.

Label the actual elevation geometry, not the text callout.

Draw a tight rectangle around the full visible canopy structure: canopy deck,
hanger rods, bolt/connection details, and visible side-profile supports that are
part of the same structure.

If a sheet has both front and side elevations, label both views. Do not label
plan views, schedules, notes, or title block symbols as canopy classes.

Hard negatives matter. Include pages/crops with:

- canopy labels and note text
- elevation tags and dimensions
- storefront lines and fascia bands
- wall panels, title blocks, schedules, and general notes
- signage, logos, and decorative panels

Recommended first batch:

- 50-150 labeled front/side elevation examples
- at least 2-3 front-elevation examples for every side-elevation example until the model reliably finds rods and bolt connections
- at least 30 hard-negative pages or crops
- 70/20/10 train/val/test split

Expected YOLO detection layout:

```text
data/canopy_yolo/
  images/
    train/
    val/
    test/
  labels/
    train/
    val/
    test/
```

Each label file should use YOLO detection rows:

```text
class_index x_center y_center width height
```

Coordinates are normalized from 0 to 1.

## 3. Group Existing Component Labels

Older datasets in this repo used separate component labels for decks, rods, and
bolt connections. Convert those ground-truth labels into one-class canopy boxes
before training:

```powershell
py -3.12 scripts/group_yolo_canopy_labels.py --dataset-dir data/training --dpi 300
```

This rewrites `labels/{train,val,test}/*.txt` as class `0` canopy detection
boxes and writes `data/training/data.yaml` with `names: {0: canopy}`.

## 4. Create Dataset YAML

```powershell
py -3.12 scripts/create_yolo_dataset_yaml.py --dataset-dir data/canopy_yolo
```

This writes `data/canopy_yolo/canopy.yaml`.

## 5. Train

Install the optional vision dependency:

```powershell
py -3.12 -m pip install -r backend/requirements-vision.txt
```

Train a small detection model:

```powershell
py -3.12 scripts/train_yolo_canopy.py --data data/training/data.yaml --base-model yolo26n.pt --epochs 80 --imgsz 1280 --batch 2
```

The script prints the final `best.pt` path. For example:

```text
model/runs/canopy-yolo/weights/best.pt
```

## 6. Fast AWS GPU Training

For larger datasets, use the AWS Batch GPU training queue. The queue scales to
zero when idle and starts a one-GPU EC2 instance only while a training job is
running. Its checked-in defaults are deliberately bounded to one 4-vCPU
`.xlarge` instance from `g6e`, `g6`, `g5`, or `g4dn`:

- `minvCpus=0`, `desiredvCpus=0`, `maxvCpus=4`
- one warm `g6.xlarge` inference worker with 4 vCPUs
- both resources remain in the normal CDK desired state; do not alternate them
  with enable/disable deployments

This combined default requires at least **8 On-Demand G and VT vCPUs**. If the
training list is intentionally expanded to a `.2xlarge` instance and
`trainingMaxVCpus=8`, the combined requirement is at least **12 G/VT vCPUs**.
Confirm or request quota separately before rollout; CDK does not change quotas.

Install CDK dependencies and synthesize locally to preview the change. Synthesis
does not deploy anything:

```powershell
cd infra
npm.cmd install
npm.cmd run synth
cd ..
```

Deployment is a separate, explicitly approved operation after quota is ready.
Once rolled out, leave both the training environment and inference worker
defined so completing a training run never requires a CloudFormation phase
switch.

Submit the current tiled training dataset:

```powershell
py -3.12 scripts/verify_yolo_tiled_dataset.py --dataset-dir data/training_tiled
py -3.12 scripts/submit_yolo_training_aws.py --dataset-dir data/training_tiled --base-model yolo26n.pt --epochs 120 --imgsz 2560 --batch 1 --workers 4
```

The submit script zips the selected dataset directory, uploads it to the stack S3 bucket,
submits an AWS Batch GPU job, and prints the Batch job id plus the run output
path. Keep custom `--s3-prefix` values under `training/yolo/`; the Batch job role
is intentionally restricted to that training area and the configured checkpoint
registry.

For a recall-oriented run, periodically save epoch checkpoints, rebalance the
training sampler, and select the top-level `best.pt` by F2 across fixed
confidence thresholds:

```powershell
py -3.12 scripts/submit_yolo_training_aws.py --dataset-dir data/training --base-model yolo26n.pt --epochs 120 --imgsz 1536 --batch 8 --workers 4 --save-period 5 --f2-confidences "0.01,0.02,0.03,0.05,0.075,0.10,0.15,0.20" --f2-min-precision 0.20 --f2-iou 0.50 --primary-metric f2 --positive-repeat 2 --negative-repeat 1
```

This keeps the original validation and test splits unchanged. The run uploads
the mAP checkpoint as `best_map.pt`, the F2 checkpoint as `best_f2.pt`, and the
configured primary checkpoint as `best.pt`. Detailed threshold results are in
`f2_sweep.json` and `f2_sweep.csv`.

### Monitor Runs

Track every training run live in a local dashboard:

```powershell
py -3.12 scripts/training_dashboard.py
```

It opens `http://127.0.0.1:8765` and shows, per run: Batch job status, a live
CloudWatch log tail, loss and precision/recall/mAP curves parsed from the logs
while the job runs (and from `results.csv` once uploaded), the input batch
(`dataset.zip`, uploaded base weights) and output batch (run artifacts,
`best.pt`, published app checkpoints, with download links). AWS Batch forgets
jobs about a week after they finish; the dashboard merges Batch with the S3
prefixes under `training/yolo/`, so older runs stay visible with their metrics.
When the training stack is torn down (`enableYoloTrainingBatch` off) it shows
the S3 history and picks up live jobs again after the next deploy. Use
`--profile`/`--region` for a non-default AWS setup and `--port` to move it.
Full guide (flags, panels, troubleshooting, and how published weights reach
the app): [training_dashboard.md](training_dashboard.md).

Use a larger model only after the fast baseline is behaving:

```powershell
py -3.12 scripts/submit_yolo_training_aws.py --dataset-dir data/training --base-model yolo26s.pt --epochs 120 --imgsz 1280 --batch -1
```

Use Spot capacity only when interruption risk is acceptable. Changing this is a
future CDK rollout, not a per-training-run phase switch:

```powershell
cd infra
npm.cmd run synth -- -c trainingUseSpot=true
cd ..
```

Optional deploy-time knobs:

```powershell
npm.cmd run synth -- -c trainingMaxVCpus=4
npm.cmd run synth -- -c trainingGpuInstanceTypes=g6e.xlarge,g6.xlarge,g5.xlarge,g4dn.xlarge
```

### Published model registry

After a successful run, the trainer publishes the best epoch from that run as
an immutable model and advances a small channel manifest:

```text
training/yolo/checkpoints/
  runs/<run-name>/model.pt
  runs/<run-name>/manifest.json
  channels/latest-candidate.json
  channels/best-validated.json       # only after regression validation
  channels/production.json           # only after explicit promotion
```

`latest-candidate` is updated automatically when training and checkpoint
publication complete. `best.pt` means the best epoch *within that training run*;
it is not automatically the best model across runs. Promote
`best-validated` only after the fixed held-out suite passes, and move
`production` explicitly. The legacy timestamped checkpoints are kept at a
minimum of 20 for compatibility, while S3 versioning and `RETAIN` protection
provide an additional recovery path.

When `data.yaml` declares a `test` split, the trainer evaluates the exact
published `model.pt` and enriches its run/channel manifests under `metrics.test`.
The candidate pointer is published first so evaluation can begin immediately;
a test-evaluation failure is recorded without discarding a valid training run.
Set `CANOPY_TRAINING_TEST_EVAL=false` only when this post-training evaluation is
intentionally disabled.

There is no manual copy into `model/weights/`, no container image rebuild, and
no worker restart between training and Vectrim testing. The worker resolves a
channel to an immutable key once per job and downloads that object into its
writable runtime cache.

## 7. Run In The App

For a local checkpoint, set these environment variables for the backend or
worker:

```powershell
$env:CANOPY_YOLO_ENABLED="true"
$env:CANOPY_YOLO_MODEL_PATH="model/runs/canopy-yolo/weights/best.pt"
$env:CANOPY_YOLO_CONFIDENCE="0.35"
$env:CANOPY_YOLO_IMGSZ="1280"
$env:CANOPY_YOLO_TILING_ENABLED="true"
$env:CANOPY_YOLO_TILE_SIZE="2560"
$env:CANOPY_YOLO_TILE_OVERLAP="0.25"
$env:CANOPY_YOLO_TILE_IMGSZ="2560"
```

Then select `Trained vision model` in the UI.

In AWS, use the remote registry configuration injected by CDK. Choose
`latest-candidate` for immediate evaluation, `best-validated` for the current
regression winner, or `production` for the promoted baseline. Prefer a channel
for the initial request, then preserve the resolved immutable model key in every
page/job of a comparison run. This keeps a channel update from mixing model
versions inside one extraction.

`POST /jobs` remains `multipart/form-data`; pass the model as a plain form field:

```text
model_ref=latest-candidate
```

It also accepts `best-validated`, `production`, `auto_latest`, `latest`, `best`,
an immutable `training/yolo/checkpoints/runs/<run-id>/model.pt` key, or a legacy
timestamped checkpoint key. Inspect a resolution without creating a job with:

```text
GET /model-weights/resolve?ref=latest-candidate
```

The public API does not promote `best-validated` or `production`. Those channel
manifests are controlled operationally after validation rather than through the
legacy global `/model-weights/select` endpoint. That legacy endpoint is disabled
unless the server-only `CANOPY_MODEL_ADMIN_TOKEN` is configured and then requires
the matching `X-Canopy-Admin-Token` request header; never expose the token to the
frontend.

Preview an explicit promotion without changing a channel:

```powershell
py -3.12 scripts/promote_yolo_model.py --channel best-validated --ref latest-candidate --dry-run
```

After reviewing held-out metrics and Vectrim overlays, promote the immutable key
with a SHA-256 guard. Promote production separately:

```powershell
py -3.12 scripts/promote_yolo_model.py --channel best-validated --ref training/yolo/checkpoints/runs/RUN_ID/model.pt --expected-sha256 SHA256 --validation-evidence s3://REPORT_BUCKET/vectrim-regressions/RUN_ID.json
py -3.12 scripts/promote_yolo_model.py --channel production --ref best-validated --expected-sha256 SHA256
```

The app sends one reduced full-page view plus overlapping 2560 px page crops to
YOLO. It offsets tile predictions into full-render coordinates, rejects boxes
clipped at internal tile edges, and applies class-aware IoU/IoS suppression
before canopy-part grouping. This keeps the final overlay and GeoJSON aligned
with the original uploaded PDF. Use the conservative `drawing_preprocess`
package when you need reviewed crops and remove/protect/ignore masks for dataset
preparation.

Use `Trained vision + SAM 3 refinement` only after the YOLO model is finding the
right object boxes and you want SAM to improve mask edges.

## Review Loop

After each training run:

1. Run 10-20 held-out PDFs through `vision_yolo` with `latest-candidate`.
2. Record the resolved run key/hash with every result and compare it with the
   current `best-validated` and `production` channels.
3. Save false positives and missed canopies as new labels.
4. Add more hard negatives when labels or notes are detected as canopies.
5. Promote the candidate only after the fixed regression suite passes.
6. Retrain from the previous validated weights or a YOLO detection base model.

Stop tuning confidence thresholds until the validation set shows stable
behavior. Bad labels usually hurt more than model size.
