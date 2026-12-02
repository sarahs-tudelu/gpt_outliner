# Atlas API workflow

Base URL: `http://127.0.0.1:8767`. Start from the app root with `python -m uvicorn canopy.app:app --host 127.0.0.1 --port 8767`. Use one server process; it owns the background tasks. Do not stop unrelated servers.

1. `GET /api/health` and `GET /api/config` inspect state and the configured models without exposing secrets. `POST /api/connection-check` checks credential and OpenAI model access without inference.
2. Upload a PDF as multipart field `file` to `POST /api/projects`. This automatically starts the Sol takeoff after indexing, with YOLO disabled by default. Set multipart `auto_analyze=false` for indexing only, or explicitly set `vision_enabled=true` to add YOLO before Sol. Remote mode returns after saving the original, with indexing and takeoff queued in the background. Store the returned project ID. Check `GET /api/projects/{id}` for sheet codes and extracted canopy hits.
3. To retry or start an indexing-only upload, use `POST /api/projects/{id}/analyze` (no body). The endpoint rejects a duplicate active or queued job. A rerun of an unchanged document reuses the cached take-off and review.
4. Poll `GET /api/projects/{id}`. Terminal job states: complete, failed, cancelled, interrupted. `complete` means the run finished, not that every dimension is resolved; inspect each system's `review_status`, `dimensions` and `issues`, and the project's `takeoff_warnings` and `takeoff_exclusions`. Values found by the backup review carry `reviewed_by`; the `takeoff_review` event lists what it accepted and rejected.
5. Each value carries its `method`, the cited text and box (`citation`), and for scaled values the endpoints and scale. Normalized coordinates reference the full displayed page, top-left origin, independent of render resolution. Inspect `/api/projects/{id}/pages/{n}/image`; source text is at `/pages/{n}/text`.
6. Download `export.json` for the complete ledger, `export.csv` for every value, or `annotated.pdf` for the source drawings with each canopy's box, scaled lines and cited text marked. Original input is `source.pdf`.

`POST /api/projects/{id}/cancel` cancels the run; the previous run's results stay in a snapshot beside the source PDF. A server restart marks running projects interrupted. Do not claim unread sheets have been inspected.

Validation: `python -m pytest -q`. `python scripts/create_demo.py` generates a synthetic 3-sheet acceptance fixture (one 20-foot by 1-foot fascia canopy, 6-foot projection, plus a nonarchitectural sheet with an A-sheet reference). It is not a construction project or an accuracy benchmark for real scanned plans. `python scripts/live_smoke.py` performs a paid real-model test on that fixture, so run it only as part of authorized integration testing.

Remote workspace: `https://d2p1hr1gk9ihek.cloudfront.net`. Browser access uses the separate workspace password; API callers use `Authorization: Bearer <service token>` and do not need Google sign-in. Never forward those tokens to browser code.

- Builder reading and VECTRIM GPT audits: upload the original PDF to `POST /api/gpt/extractions`, save its Atlas ID, then poll `GET /api/gpt/extractions/{id}`. Upload starts the Atlas agent unless `browser_audit_on_upload=false`. `/browser-audit` and `/browser-audit/start` explicitly start it. `/api/gpt` always disables YOLO so VECTRIM's preceding vision work is not repeated. External VECTRIM IDs are not Atlas IDs.
- YOLO: `/api/yolo` is the authenticated facade to the configured remote vision service, with the existing job/document and model-catalog contracts. Native Atlas optional vision still goes through VECTRIM and requests `browser_audit_on_upload=false`.
- Chat UI stays in Builder. Atlas keeps the service-only `/questions/stream` reading contract and the drawing viewer, confirmations and exports. Deployment and recovery are documented in the application `deploy/README.md`.
