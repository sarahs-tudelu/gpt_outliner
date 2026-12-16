# Canopy Atlas

An application for evidence-led canopy and pergola takeoffs from building drawing PDFs. Upload drawings, run the take-off, and review each canopy with a source cited for every dimension and checked against the PDF. Drawing chat stays in Tudelu Builder; Atlas supplies the drawing workspace and processing APIs.

## Start

```powershell
python -m pip install -e '.[test]'
./start.ps1
```

Open http://127.0.0.1:8767. Local mode binds to loopback and needs no browser sign-in. PDFs and the SQLite ledger live in ignored `data/`. Use one server process. The remote deployment uses a separate password, HTTPS, service tokens and persistent storage; see [remote operation](deploy/README.md).

Copy `.env.example` to `.env` for another machine. Set either `OPENAI_API_KEY` or `CANOPY_AWS_SECRET_ID`. An explicit AWS secret takes precedence over the environment key. AWS uses the standard boto3 credential chain and configured region. Plain string secrets and JSON fields `OPENAI_API_KEY`, `api_key`, `openai_key`, or `key` are supported. No secret is sent to the browser or exported. This machine is configured to read the existing `playwright/openai` secret at runtime. Claude models need `ANTHROPIC_API_KEY`, or an `anthropic_api_key` field in the AWS secret.

## Workflow

1. **Upload and index.** PyMuPDF extracts text and coordinates, identifies current title-block sheet codes (`A101`, `A-201`, `A.2.1`…), scans for canopy terminology and scale labels, and records duplicate sheets. Tesseract OCR is used when installed; pages with no usable text are marked for the take-off to look at as images. Atlas automatically starts the Sol takeoff after indexing. API callers can request indexing only with multipart `auto_analyze=false`.
2. **Take-off.** One conversation per document (`canopy/takeoff.py`, prompt `canopy/prompts/takeoff.md`), on gpt-6.1-sol at `high` by default (`CANOPY_TAKEOFF_MODEL`, `CANOPY_TAKEOFF_EFFORT`), reads the set the way an estimator does: text first, images only where needed. It starts from a sheet index and every text-layer line that names a canopy-like term, and has four tools: text search, the text of a page region, contact sheets of whole pages, and close-ups with native PDF text and vector endpoints (`inspect_pdf_regions`). It returns every canopy with its width, projection and fascia, each with a citation, plus what it excluded and why. Tool calls from one turn run together. A repeated installation of an identical type names the earlier entry (`same_as`) instead of rewriting its citations; the server copies that entry's values and elevation, section and detail views into it, so every installation is still checked and reported on its own, at its own plan location.
3. **Check every value.** The server keeps every value but sends it to review unless its check passes. A printed or schedule value must be printed at the cited place (a schedule value on its tag's row). A scaled value is recomputed from its endpoints and the view's printed scale, which must agree with a printed calibration span within 2.5%. A pergola height taken from two printed level marks is recomputed from the marks.
4. **Backup review.** When the take-off leaves values the server cannot accept (missing, or failing a check), a backup reviewer (`CANOPY_TAKEOFF_REVIEW_MODEL`, gpt-6.1-sol by default; empty turns it off) gets the take-off and only those values, with the same tools (`canopy/prompts/takeoff_review.md`). A reviewer value is kept only where the take-off has none or its value failed a check, and the reviewer's value passes the same check. It never replaces a confirmed value, and never adds or reclassifies canopies. Reviewed values carry `reviewed_by`, the app labels them, and a `takeoff_review` event lists what was accepted and rejected. A failed review keeps the take-off's values and adds a warning.
5. **Review and export.** Select a canopy or dimension to navigate to its source. Review unresolved and unverified values, warnings and exclusions under **Exceptions**. Export every value to CSV, the full ledger to JSON, or the source drawings with each canopy's location box, scaled lines and cited text marked to PDF.

An analysis completing does **not** certify all dimensions. `ready` canopies have every required value printed in the PDF, checked against it, and no recorded issue. A scaled value that passes its check still waits for a person to confirm it, since the sheets do not print it; it does not call the backup review. Other canopies remain `needs_review`. Model readings are evidence proposals; real drawing sets still need visual verification. The synthetic acceptance fixture checks the software path, not production takeoff accuracy.

Each item is tagged with a Tudelu product, canopy or pergola (trellises and open or louvered overhead frames), and with a canopy type; sunshades and awnings are canopies with canopy type `sunshade` or `awning`, so an estimator can keep or drop them. Pergolas also carry a clear height (printed, scaled, or the difference between two printed level marks), a post count with the plan region it was counted on (not machine-checked), and an optional slat, louver or rafter spacing; a missing height or post count sends a pergola to review, a missing spacing does not. Canopies get an approximate box on each plan or elevation instead of a traced outline. The Builder integration (`/api/tudelu`) returns only the product matching the drawing's `project_type` and reports the other products' counts under `browser_audit.summary.other_products`.

## Drawing navigation

Each canopy has a consistent color across its location box, scaled measurement lines, source labels and sidebar ID. Everything marked on the current sheet is visible; select a line or label to inspect its canopy, or a dimension to jump to the text it cites. Labels stay readable at every zoom level.

Remote uploads expose every source sheet before indexing finishes and report the page currently being indexed. OCR, rendering and PDF inspection run in cancellable child processes, so a large scanned set cannot hold the web server's Python interpreter. Interrupted indexing is retried before takeoff starts. Failed page-image requests retry automatically and expose a **Retry page** button.

Drag the drawing to pan, use the mouse wheel to zoom toward the pointer, or pinch with two fingers on a touchscreen/trackpad. Double-click to zoom in (Shift + double-click zooms out). Use **Fit page** to see the entire sheet or **Focus canopy** to frame the selected system. With the drawing focused, arrow keys pan, `+` / `-` zoom, and `F` / `0` fit the page.

## Canopy IDs and earlier results

Each canopy gets one ID (`C-01`, `C-02`…) for the run, and that ID and its color follow it across every plan, elevation, section and detail the take-off cites. Select an entry under **Same canopy / all source views** to open that view.

Every run replaces the previous run's canopies; the previous run's results are kept beside the source PDF as `snapshot-<run id>.json`. The staged page-worker pipeline that ran before conversation mode was removed on 2026-11-10. Drawing sets it analyzed still show their saved results, including the **Evidence ledger** and **Elevation map** tabs, until they are run again.

## Reproducibility and token use

- Concise, versioned prompts are in `canopy/prompts/`; response schemas in `canopy/schemas.py`.
- Text search, scale parsing, citation checks, conversion and exports use deterministic code.
- Successful results are cached by exact prompt, schema, model, effort, tools, document-tool version and source digest (the review also by its opening message). Reruns of an unchanged document reuse them at no cost. Failures are not cached.
- One conversation keeps its context as a cached prefix: tools stay in every request (disabled on the final turn), and the output schema is sent as a plain format so a turn that narrates beside its tool calls does not end the run. Reasoning items are replayed with `store=False`. `CANOPY_TAKEOFF_ROUNDS` (default 40) and `CANOPY_TAKEOFF_DEADLINE_SECONDS` (default 2400) bound the take-off; `CANOPY_TAKEOFF_REVIEW_ROUNDS` (20) and `CANOPY_TAKEOFF_REVIEW_DEADLINE_SECONDS` (1200) bound the review. Usage events keep real input, output and cached token counts, response IDs and elapsed time.
- Setting `CANOPY_TAKEOFF_MODEL` (or the review model) to a Claude model (`claude-opus-5-5`, `claude-sonnet-5-5`) runs the same conversation, tools, output schema and server checks through Anthropic's Messages API (`canopy/claude.py`). The take-off schema goes in the system prompt rather than as a structured-output format (with the four tools, Anthropic's API refuses the combined grammar as too large); a reply that does not validate is sent back with its validation errors. History is append-only with automatic prompt caching, images stop being attached once a conversation holds 24 MB of them (the API's request limit is 32 MB), and a declined request falls back server-side to another Claude model unless `CANOPY_CLAUDE_FALLBACKS=0`; the ledger records which model served each turn.
- Sol was chosen on 2026-11-09: on the nine test sets it agreed with Astra on every value both gave, at about a fifth of the cost, but left more values for review. The backup review moved from Astra to Sol on 2026-12-16: on the same take-offs of Fernandina, Hephzibah, Depew and Prospect both accepted exactly the same values, and Sol cost $0.14-0.29 per set against $0.64-1.55. The take-off moved from `xhigh` to `high` effort the same day: on six test sets it confirmed the same values, 20-35% faster. Conversation mode replaced the staged pipeline after matching it on CFA Fishkill and self-storage at 24-38% of its cost (2026-11-05).
- Builder questions (`/api/tudelu/questions/stream`) are answered by one request with the most relevant sheets, on `CANOPY_QUESTION_MODEL` (gpt-6-luna at `high` by default).
- Cancellation stops the run and keeps the previous results' snapshot. Restarted jobs are marked interrupted; rerun to reuse the cache.
- The reusable skill is in `skills/canopy-atlas-takeoff/` and is installed in this user's Codex skills directory. Its reference describes the API workflow without copying prompts into every request.

## Validation

```powershell
python -m pytest -q
python scripts/create_demo.py
```

Upload `examples/canopy-demo.pdf` for a known synthetic case: one hanger-rod canopy, 20 ft wide, 1 ft fascia, 6 ft projection. The third sheet is mechanical and includes an architectural cross-reference to exercise sheet classification.

`python scripts/live_smoke.py` runs the complete fixture through the real configured models and records results in `data/`. It consumes API tokens. No test substitutes fake measurements for model output in the UI.

The server API is documented at `/docs`. Unit/integration tests cover dimension and scale parsing, every citation check (printed, schedule row, scaled, level marks), the take-off and review conversations on OpenAI and Claude, review merging, region reading on rotated pages, sheet identification, duplicate detection, concurrent ledger writes, cancellation and failure states, and the exports.

## Implementation notes

Python 3.11+, FastAPI, PyMuPDF, the OpenAI Responses API (and optionally Anthropic's Messages API), SQLite, and a build-free HTML/CSS/JS interface. Use one uvicorn worker; distributed execution would require a separate job queue and worker ownership. PDF uploads have no application-imposed file-size or page-count limit and stream to disk in 1 MB chunks. Large sets take longer and use more tokens. Jobs send selected page text and images to the configured model APIs; source files are retained locally.

Scaled dimensions use `PDF points × scale ratio × 25.4 / 72` millimeters, measured on the displayed (rotated) page. A calibration disagreement above 2.5%, or a reported value more than 2.5% from its endpoints, sends a scaled value to review. These are configurable-in-code review tolerances, not guarantees of drawing precision. Printed and schedule values keep the cited text and its box.

Model/API references: [GPT-6 Luna](https://developers.openai.com/api/docs/models/gpt-6-luna), [GPT-6 Astra](https://developers.openai.com/api/docs/models/gpt-6-astra), [Structured outputs](https://developers.openai.com/api/docs/guides/structured-outputs).


### VECTRIM vision with the Atlas audit

The primary UI remains Canopy Atlas. Direct Atlas uploads default to Sol takeoff and start automatically after indexing. YOLO vision is optional: choose it explicitly to add candidate detection before Sol. The picker loads VECTRIM's catalog only when vision is selected, so Sol uploads work independently of the vision service. VECTRIM currently accepts one checkpoint override: the other view family uses its configured default. Both elevation and plan checkpoints are listed, including review candidates.

`canopy/vision.py` calls only the VECTRIM API (`VECTRIM_API_BASE_URL` and server-side `VECTRIM_SERVICE_TOKEN`). It never runs YOLO locally. Uploads explicitly set `browser_audit_on_upload=false`. Saved receipts and original-page prediction evidence are reused across retries; upload reuse includes the model selection. Remote failures remain failures, and Atlas never accepts VECTRIM predictions as final measurements.

The native analyze endpoint, GPT `/api/gpt/extractions/{id}/browser-audit`, Tudelu `/api/tudelu/extractions/{id}/browser-audit`, and compatible `/api/vectrim/extractions/{id}/browser-audit` all run the same Atlas pipeline. Native Atlas and Tudelu uploads default to vision disabled; only `/api/vectrim/extractions` defaults to YOLO enabled. Explicit `vision_enabled` selections are honored except on `/api/gpt`, which always disables YOLO. Integration uploads retain `browser_audit_on_upload=false` to skip automatic analysis. These API IDs are Atlas project IDs returned by its upload. The service-authenticated question stream also routes forced audits into that pipeline. Sol performs the source takeoff and reviews unresolved values. Builder measurement completion and confirmation remain available on request (`/complete-measurements`, or a question with `review_measurements`); an analysis no longer runs completion by itself, so its result is final when the take-off and review finish. No legacy VECTRIM GPT audit is called by this path.

Use `/api/gpt` for Builder reading and VECTRIM GPT audit integration. Uploading there always disables a second YOLO pass. Use `/api/yolo` as the service-authenticated facade for VECTRIM's existing remote YOLO jobs, documents and model catalog. It streams to `CANOPY_YOLO_API_URL`; training, corrections and global model-selection mutations are not exposed. These endpoints do not automatically reconfigure production callers. See [the API contracts and deployment procedure](deploy/README.md).

On this machine, `node scripts/start-canopy-atlas-service-local.cjs` in the Tudelu frontend repository starts this workspace on port 8770 and injects the existing server credentials without printing them. `CANOPY_ATLAS_SOURCE_DIR` can override the workspace location. The separate original VECTRIM benchmark and remote production deployments retain their own configuration.

### Source layout

`canopy/` contains the Atlas UI, GPT pipeline, shared ledger and authenticated API adapters. [`vision_service/`](vision_service/README.md) holds the retained remote YOLO API, workers, checkpoints and service tests. Its dependencies are separate from Atlas, and its GPU/model files are excluded from the Atlas image. Atlas is the only user-facing application in this workspace.

The retired application sources, Git history, drawings and training datasets are recoverable under the location recorded in `tmp/canopy-retirement-current.json`. They are not runtime dependencies. The obsolete frontend, training UI and generated build/dependency caches are removed from the active source tree.
