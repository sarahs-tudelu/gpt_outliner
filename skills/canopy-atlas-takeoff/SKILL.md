---
name: canopy-atlas-takeoff
description: Run or audit Canopy Atlas PDF canopy and pergola takeoffs, where one model conversation cites a source for every dimension and the server checks each citation against the PDF. Use for Canopy Atlas workflows.
---

Use the local app at `C:/Users/sarah.simbulan/gpt_outliner`; launch `./start.ps1` when needed. Keep the original PDF and one ledger record per physical canopy. Read [the API workflow](references/workflow.md) only when operating or debugging a run.

The executable workflow is authoritative: `canopy/pipeline.py` runs one job, `canopy/takeoff.py` holds the take-off conversation, its tools and the citation checks, and `canopy/prompts/takeoff.md` and `takeoff_review.md` hold the instructions. Do not paste the whole skill or a PDF's full extracted text into a request.

- Index locally first. Title-block sheet codes, text lines with boxes, canopy terms and scale labels come from the PDF text layer. Preserve source PDF page numbers, duplicate markers and text provenance. A failed text search is not proof of absence: unlabeled canopies are found by looking at the sheets.
- The take-off (gpt-6.1-sol at `xhigh` by default) is one conversation per document. It reads text first and looks at images only where needed, using four tools: text search, the text of a page region, contact sheets of whole pages, and close-ups with native text and vector endpoints. Every width, projection and fascia (and, for pergolas, height, posts and optional spacing) comes back with a citation.
- The server accepts a value only when its check passes: printed and schedule values must be printed at the cited place (schedule values on the tag's row); a scaled value is recomputed from its endpoints and the view's printed scale, which must agree with a printed calibration span; a height from two level marks is recomputed from the marks. Everything else stays visible as unresolved or unverified.
- A backup reviewer (gpt-6-astra by default) gets only the values the server could not accept. Its values are kept only where they pass the same checks; it never replaces a confirmed value, adds canopies or reclassifies them.
- Use each view's own scale. Never transfer a neighboring scale, swap width and projection, measure rods as fascia, or fill a missing value with a typical one. A value printed once for a type (typical detail, schedule row, note with a stated scope) applies to every canopy of that type only when the drawing says so.
- Verify source citations and the PDF, not just a completion badge. Report `ready` canopies separately from those that need review.

Keep retries economical: rerun the same project to reuse its cached results, and change only the affected prompt or input. Cache keys include prompt, schema, model, effort, tools and the source digest. Never cache failures. Report measured token usage and cache hits; do not promise a fixed token reduction.

Credentials stay in backend memory. Explicit `CANOPY_AWS_SECRET_ID` takes precedence over `OPENAI_API_KEY`; never print secret values or copy them into source, browser code or exports. Local mode binds to loopback without sign-in. Remote Atlas uses HTTPS and a workspace password for browser uploads, with separate server-side service tokens for GPT and YOLO APIs. Chat belongs in Tudelu Builder, not in the Atlas UI.
