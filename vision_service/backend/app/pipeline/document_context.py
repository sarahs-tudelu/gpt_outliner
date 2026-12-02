"""Native drawing-set context; coordinates always belong to their source page."""
from __future__ import annotations

import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import fitz

from .system_context import CANOPY_TEXT, TAG_ROW, TAG_ONLY, _tag_key, bbox_distance, prepare_classification_context, bound_canopy_anchors, split_keynote_rows
from .view_routing import classify_view_family
from .view_identity import feature_view_family
from .canopy_identifiers import IDENTIFIER, LOCATION, identifier_evidence

VERSION = "drawing-set-context-v1"
LABEL_SELECTION = "semantic-priority-v3"
NATIVE_PDF_LOCK = threading.RLock()
SHEET = re.compile(r"\b([A-Z]{1,3}\s*[-]?\s*\d{1,3}(?:\.\d{1,3})?)\b", re.I)
REFERENCE = re.compile(r"\b([A-Z0-9]+)\s*/\s*([A-Z]{1,3}\s*[-]?\s*\d{1,3}(?:\.\d{1,3})?)\b", re.I)
FACE = re.compile(r"\b(north|south|east|west|northeast|northwest|southeast|southwest)\b", re.I)
LEVEL = re.compile(r"\b(?:level|floor)\s+(\d+[A-Z]?|GROUND|BASEMENT|MEZZANINE|ROOF|[A-Z])\b", re.I)


def describe_page(bundle: dict[str, Any]) -> dict[str, Any]:
    texts = bundle.get("texts") or []
    width, height = float(bundle.get("page_width") or 0), float(bundle.get("page_height") or 0)
    title_entries = [entry for entry in texts if entry["bbox"][0] >= width * .68 or entry["bbox"][1] >= height * .76]
    codes = [match.group(1) for entry in title_entries
             if (match := SHEET.fullmatch(entry["text"].strip())) and not IDENTIFIER.fullmatch(entry["text"].strip())]
    from .view_localization import routed_family
    routing = routed_family(bundle, "auto")
    # Preserve structured definitions before semantic filtering drops headers or
    # unrelated material rows. Their coordinates remain on this source page.
    table_entries = [{**entry, "id": f"text-{index + 1:04d}", "bbox_pdf": entry["bbox"],
                      "weak_anchor": entry.get("source") == "luna_vision"}
                     for index, entry in enumerate(texts)]
    split_rows, table_members = split_keynote_rows(table_entries)
    label_entries = [entry for index, entry in enumerate(texts) if f"text-{index + 1:04d}" not in table_members]
    label_entries.extend({"text": row["text"], "bbox": row["bbox_pdf"], "source": row.get("source", "pdf_text")}
                         for row in split_rows)
    # Retain only spatial labels/references/definitions, never transplant another
    # page's coordinates into the current page's classification anchors.
    relevant = [entry for entry in label_entries if CANOPY_TEXT.search(entry["text"]) or IDENTIFIER.search(entry["text"])
                or REFERENCE.search(entry["text"]) or LOCATION.search(entry["text"]) or TAG_ROW.match(entry["text"]) or TAG_ONLY.match(entry["text"])
                or re.search(r"\b(?:plan|elevation|section|detail|level|floor)\b", entry["text"], re.I)]
    def priority(entry: dict[str, Any]) -> int:
        text = entry["text"]
        return (0 if IDENTIFIER.search(text) or LOCATION.search(text) else 1 if REFERENCE.search(text) else 2 if CANOPY_TEXT.search(text)
                else 3 if re.search(r"\b(?:plan|elevation|section|detail|level|floor)\b", text, re.I)
                else 4 if TAG_ROW.match(text) else 5)
    relevant.sort(key=priority)
    titles = [entry["text"] for entry in title_entries if re.search(r"\b(?:plan|elevation|section|detail|schedule)\b", entry["text"], re.I)]
    return {"page_number": int(bundle["page_number"]), "sheet_code": codes[-1] if codes else None,
            "sheet_title": titles[-1] if titles else routing.get("evidence"),
            "view_family": routing["view_family"], "view_routing": routing,
            "faces": [], "level": None, "labels": [{**entry, "text": entry["text"][:2000]} for entry in relevant[:160]],
            "label_selection": LABEL_SELECTION,
            "labels_truncated": max(0, len(relevant) - 160),
            "text_preprocessing": bundle.get("text_preprocessing"),
            "vector_callouts": bundle.get("vector_callouts", []),
            **({"view_regions": bundle["view_regions"]} if "view_regions" in bundle else {}),
            "view_localization": bundle.get("view_localization"),
            "page_width": width, "page_height": height}


def resolve_document_keynotes(pages: list[dict[str, Any]]) -> None:
    """Recover shared meanings after scanned-page labels become available."""
    context = {"version": VERSION, "pages": pages}
    for page in pages:
        features = [f for f in page.get("features") or [] if f.get("properties", {}).get("bbox_pdf")]
        # A mixed sheet keeps each detector's identity rules; the sheet title
        # cannot convert a plan proposal into an elevation feature.
        for family in ("plan", "elevation"):
            selected = {index for index, feature in enumerate(features)
                        if feature_view_family(feature, page.get("view_family")) == family}
            if not selected:
                continue
            bundle = {"page_number": page["page_number"], "document_page_number": page["page_number"],
                      "view_family": family, "document_context": context, "texts": page.get("labels") or [],
                      "vector_callouts": page.get("vector_callouts") or []}
            prepare_classification_context(bundle)
            # Preserve competition from every graphic on the sheet. Splitting
            # the nearest-label search by family could bind one tag twice.
            bound = bound_canopy_anchors([{"bbox_pdf": f["properties"]["bbox_pdf"]} for f in features], bundle, page.get("keynote_tags") or [])
            for index, anchors in bound.items():
                if index not in selected:
                    continue
                shared = [anchor for anchor in anchors if anchor.get("resolution_source") == "drawing_set_table"]
                if not shared:
                    continue
                props = features[index]["properties"]
                diagnostics = props.setdefault("diagnostics", {})
                diagnostics.setdefault("text_anchors", []).extend(shared)
                diagnostics["document_keynote_resolution"] = True
                if family == "plan" and props.get("class") == "projection_candidate":
                    props["class"] = "canopy"
                    diagnostics["view_family"] = "plan"
                    weak = any(anchor.get("weak_anchor") for anchor in shared)
                    diagnostics["identity_state"] = "weak" if weak else "keynote_resolved"
                    diagnostics.setdefault("identity_sources", []).append("drawing_set_table")
                    reasons = [r for r in diagnostics.get("review_reasons") or [] if r != "identity_unresolved"]
                    if weak:
                        reasons.append("weak_anchor")
                    diagnostics["review_reasons"] = sorted(set(reasons))
                    diagnostics["needs_review"] = props["needs_review"] = bool(reasons)


def open_source_pdf(source):
    """Keep large drawing sets file-backed instead of duplicating PDF bytes."""
    return fitz.open(stream=source, filetype="pdf") if isinstance(source, (bytes, bytearray)) else fitz.open(source)


def extract_document_context(pdf_bytes, page_numbers: list[int], *, settings=None, on_progress=None,
                             native_preparation=None) -> dict[str, Any]:
    from .text_preprocess import recover_pdf_text
    from .view_localization import prepare_view_localization, localize_prepared_views
    pages = []
    with NATIVE_PDF_LOCK, open_source_pdf(pdf_bytes) as document:
        prepared = None
        if native_preparation is not None:
            from .native_preparation import validate_native_preparation
            prepared = validate_native_preparation(native_preparation, pdf_bytes, document, page_numbers)
        for index, number in enumerate(page_numbers):
            if on_progress:
                on_progress("Reading text anchors", number, index, 2 * len(page_numbers))
            page = document[number - 1]
            texts = []
            # Default DICT extraction decodes every embedded image. Large scanned
            # sets can exhaust the API/worker memory before any model is called.
            blocks = [] if prepared is not None else page.get_text(
                "dict", flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES).get("blocks", [])
            for block in blocks:
                for line in block.get("lines", []):
                    text = " ".join(" ".join(span.get("text", "") for span in line.get("spans", [])).split())
                    if text:
                        texts.append({"text": text, "bbox": list(fitz.Rect(line["bbox"]) * page.rotation_matrix), "source": "pdf_text"})
            bundle = {"page_number": number, "page_width": page.rect.width,
                      "page_height": page.rect.height, "texts": texts,
                      "embedded_images_count": len(page.get_images(full=True))}
            if prepared is not None:
                bundle = prepared[number]
            if settings is not None:
                recover_pdf_text(page, bundle, settings)
            pages.append({"bundle": bundle, **describe_page(bundle)})
            fitz.TOOLS.store_shrink(100)
        context = {"version": VERSION, "pages": [{k: v for k, v in p.items() if k != "bundle"} for p in pages]}
        concurrency = settings.view_localization_concurrency if settings is not None else 1
        completed = 0
        # Keep PyMuPDF access serial and at most one batch of previews in memory.
        # Only image-reading requests run concurrently; final pages retain source order.
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            for start in range(0, len(pages), concurrency):
                pending = {}
                for item in pages[start:start + concurrency]:
                    bundle = item.pop("bundle")
                    bundle["document_context"] = context
                    if on_progress:
                        on_progress("Separating plan and elevation regions", item["page_number"], len(pages) + completed, 2 * len(pages))
                    payload = prepare_view_localization(document[item["page_number"] - 1], bundle, settings)
                    pending[executor.submit(localize_prepared_views, bundle, payload, settings)] = (item, bundle)
                    fitz.TOOLS.store_shrink(100)
                for future in as_completed(pending):
                    item, bundle = pending[future]
                    future.result()
                    if settings is not None:
                        item.update(describe_page(bundle))
                        item["inference_texts"] = bundle["texts"]
                    completed += 1
                    if on_progress:
                        on_progress("Separating plan and elevation regions", item["page_number"], len(pages) + completed, 2 * len(pages))
    return {"version": VERSION, "pages": pages,
            "native_preparation": {"source": "vectrim" if native_preparation is not None else "outliner",
                                   "schema": native_preparation["schema"] if native_preparation is not None else None}}


def shared_definitions(context: dict[str, Any] | None, current_page: int) -> dict[str, list[dict[str, Any]]]:
    definitions: dict[str, list[dict[str, Any]]] = {}
    for page in (context or {}).get("pages") or []:
        if page["page_number"] == current_page:
            continue
        for label in page.get("labels") or []:
            row = TAG_ROW.match(label["text"])
            if row:
                definitions.setdefault(_tag_key(row[1]), []).append({
                    "text": label["text"], "source": label.get("source", "pdf_text"),
                    "source_page_number": page["page_number"], "source_sheet_code": page.get("sheet_code"),
                    "source_bbox_pdf": label["bbox"], "weak_anchor": label.get("source") == "luna_vision",
                })
    # Conflicting meanings must not become shared canopy evidence.
    return {tag: entries for tag, entries in definitions.items()
            if len({TAG_ROW.match(entry["text"])[2].strip().casefold() for entry in entries}) == 1}


def apply_document_context(bundle: dict[str, Any], context: dict[str, Any] | None, page_number: int | None = None) -> None:
    if not context:
        return
    bundle["document_page_number"] = page_number or int(bundle["page_number"])
    bundle["document_context"] = context
    prepare_classification_context(bundle)


def enrich_page_features(page: dict[str, Any]) -> None:
    """Bind local view captions and references to individual graphic proposals."""
    features = page.get("features") or []
    for feature in features:
        props = feature.setdefault("properties", {})
        diagnostics = props.setdefault("diagnostics", {})
        bbox = props.get("bbox_pdf")
        labels = []
        if bbox:
            for label in page.get("labels") or []:
                lb = label["bbox"]
                # Explicit leaders own these labels. Proximity cannot bind the
                # same code to a second canopy (or rescue an ambiguous leader).
                if any(c["text"] == label["text"] and bbox_distance(c["bbox_pdf"], lb) <= 1
                       for c in page.get("vector_callouts", [])):
                    continue
                distance = bbox_distance(bbox, lb)
                caption = re.search(r"\b(?:elevation|section|detail|plan)\b", label["text"], re.I)
                limit = 144 if caption and lb[0] <= bbox[2] and lb[2] >= bbox[0] else 3 * max(1, lb[3] - lb[1])
                if distance > limit:
                    continue
                # A caption equally close to another assembly is ambiguous.
                others = [bbox_distance(other["properties"]["bbox_pdf"], lb) for other in features
                          if other is not feature and other.get("properties", {}).get("bbox_pdf")]
                if others and min(others) <= distance + 2:
                    continue
                labels.append(label)
        labels.extend(label for label in diagnostics.get("vector_callout_labels", []) if label not in labels)
        anchors = diagnostics.get("text_anchors") or []
        texts = [str(anchor.get("text") or "") for anchor in anchors] + [label["text"] for label in labels]
        weak = any(label.get("source") == "luna_vision" for label in labels) or any(anchor.get("weak_anchor") for anchor in anchors)
        diagnostics.update(identifier_evidence(anchors, labels))
        diagnostics["document_label_weak"] = weak
        refs = list(diagnostics.get("callout_references") or [])
        for text in texts:
            for match in REFERENCE.finditer(text):
                if not any(str(r.get("detail_number")) == match[1] and
                           re.sub(r"[\s_-]", "", str(r.get("sheet_code"))).upper() ==
                           re.sub(r"[\s_-]", "", match[2]).upper() for r in refs):
                    refs.append({"detail_number": match[1], "sheet_code": match[2]})
        diagnostics["callout_references"] = list({(str(r.get("detail_number")), str(r.get("sheet_code"))): r for r in refs}.values())
        captions = [label["text"] for label in labels if re.search(r"\b(?:elevation|section|detail|plan)\b", label["text"], re.I)]
        diagnostics["view_captions"] = captions
        detail_numbers = {match[1] for text in captions if (match := re.match(r"\s*([A-Z0-9]+)\s+", text))}
        diagnostics["detail_numbers"] = sorted(detail_numbers)
        faces = {match[1].lower() for text in captions for match in FACE.finditer(text)}
        if len(faces) == 1:
            diagnostics["face"] = faces.pop()
        levels = {match[1].upper() for text in texts for match in LEVEL.finditer(text)}
        if len(levels) == 1:
            diagnostics["level"] = levels.pop()
