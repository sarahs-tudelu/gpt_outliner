# Remote vision service

This directory preserves the YOLO service used by VECTRIM within the Atlas workspace. The user-facing application, GPT reading and audit pipeline are in `../canopy/`. Atlas requests vision through the remote VECTRIM API; moving these files does not enable local model inference.

- `backend/`: FastAPI vision jobs, document composition, model catalog and inference helpers.
- `workers/geometry/`: queue dispatcher; `Dockerfile.digitalocean` sends GPU work to RunPod.
- `workers/runpod/`: GPU handlers and image definitions.
- `workers/runpod_termination_guard/`: worker lifecycle helper.
- `model/`, `.runpod-build/`: preserved checkpoint files and metadata. Keep these out of source commits and the Atlas image.
- `configs/`: elevation/plan class schemas and document-composition settings.
- `tests/`: service tests and fixtures; `scripts/`: synthetic fixtures and model promotion helper.
- `deploy/digitalocean/compose.yaml`: API/dispatcher deployment definition. Existing external image and Compose names remain stable.

Build paths remain relative to this directory. For example, the API's Docker build context is `backend`, and the dispatcher uses this directory with `workers/geometry/Dockerfile.digitalocean`. Atlas's root Dockerfile and release packager include only `canopy/` and do not package this service or its checkpoints.

The service uses Python 3.12 and `backend/requirements.txt`; model workers also use `backend/requirements-vision.txt`. These requirements do not need to be installed to run Atlas. Run the retained tests from this directory with `py -3.12 -m pytest` in the service development environment.

Relocation validation on 2026-11-10: 453 service tests pass. Three existing tests fail in both this directory and a clean extraction of the archived original source: the two pipeline checkpoint-refresh tests in `test_model_weight_refresh.py` and the missing-plan-checkpoint test in `test_plan_projections.py`. Their baseline output is saved in the recovery directory. Atlas's separate 106-test suite passes.

Original drawings, training datasets, Git history, uncommitted source edits and retired UI/training source are preserved in the recovery directory referenced by `../tmp/canopy-retirement-current.json`. `migration.json` records original-to-new paths and SHA-256 hashes; `working-source.zip` and `pending.patch` preserve the old working tree. The recovery files are outside the active application and deployment packages.
