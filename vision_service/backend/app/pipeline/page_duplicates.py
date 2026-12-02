"""Conservative same-PDF page grouping; never rewrite or renumber the PDF."""
from __future__ import annotations

import hashlib
import re
from typing import Any

from .document_context import NATIVE_PDF_LOCK, open_source_pdf

VERSION = "duplicate-pages-v1"
_REF = re.compile(r"\b(\d+)\s+\d+\s+R\b")
_NUMBER = re.compile(rb"[-+]?(?:\d*\.\d+|\d+)(?:[Ee][-+]?\d+)?")


def _graphic_overlay(extended: bytes, base: bytes) -> bool:
    # Exporters sometimes wrap the original stream and append a measurement
    # stroke. Keep these as explicitly marked variants, not exact duplicates.
    if len(base) < 1000 or not extended.startswith(b"q\n" + base):
        return False
    tail = extended[len(base) + 2:]
    if not tail.startswith(b"Q") or len(tail) > 64_000:
        return False
    tokens = _NUMBER.sub(b" ", tail).replace(b"[", b" ").replace(b"]", b" ").split()
    return bool(tokens) and all(t in {b"q", b"Q", b"rg", b"RG", b"w", b"d", b"m", b"l", b"c", b"h", b"f", b"S"} for t in tokens)


def find_duplicate_pages(source, page_numbers: list[int], *, reviewed_markup_pairs=()) -> dict[str, Any]:
    groups: list[dict[str, Any]] = []
    seen: dict[str, dict] = {}
    with NATIVE_PDF_LOCK, open_source_pdf(source) as pdf:
        resource_cache: dict[int, str] = {}

        def resource_hash(xref: int, ancestors=frozenset()) -> str:
            if xref in resource_cache:
                return resource_cache[xref]
            if xref in ancestors:
                # Fail closed across separately encoded cyclic resource graphs.
                return f"cycle-{xref}"
            obj = pdf.xref_object(xref, compressed=False)
            obj = _REF.sub(lambda m: resource_hash(int(m[1]), ancestors | {xref}), obj)
            digest = hashlib.sha256(obj.encode())
            if pdf.xref_is_stream(xref):
                digest.update(pdf.xref_stream(xref))
            resource_cache[xref] = digest.hexdigest()
            return resource_cache[xref]

        previous = None
        for number in sorted(set(page_numbers)):
            page = pdf[number - 1]
            content = b"".join(pdf.xref_stream(xref) for xref in page.get_contents())
            resources = pdf.xref_get_key(page.xref, "Resources")[1]
            resources = _REF.sub(lambda m: resource_hash(int(m[1])), resources)
            resources = re.sub(r"/ExtGState\s*<<\s*>>", "", resources)
            # Invisible navigation links are not drawing content. Keep every
            # original PDF page accessible, including its individual links.
            annotations = []
            annotation_type, annotation_refs = pdf.xref_get_key(page.xref, "Annots")
            if annotation_type == "xref":
                annotation_refs = pdf.xref_object(int(annotation_refs.split()[0]))
            for match in _REF.finditer(annotation_refs):
                ref = int(match[1])
                invisible_link = (pdf.xref_get_key(ref, "Subtype")[1] == "/Link"
                                  and pdf.xref_get_key(ref, "Border")[1] == "[0 0 0]"
                                  and pdf.xref_get_key(ref, "AP")[0] == "null"
                                  and (pdf.xref_get_key(ref, "BS")[0] == "null"
                                       or pdf.xref_get_key(ref, "BS/W")[1] == "0"))
                if not invisible_link:
                    annotations.append(ref)
            # All other annotations fail closed; revisions/notes stay separate.
            shape = repr((tuple(page.rect), tuple(page.cropbox), page.rotation,
                          pdf.xref_get_key(page.xref, "UserUnit"), resources, annotations))
            digest = hashlib.sha256(shape.encode() + content).hexdigest()
            group = seen.get(digest)
            variant = False
            # A small vector change could be an important drawing revision.
            # Group variants only after explicit source-page inspection.
            if (group is None and previous and (previous["number"], number) in reviewed_markup_pairs
                    and previous["shape"] == shape):
                variant = _graphic_overlay(previous["content"], content) or _graphic_overlay(content, previous["content"])
                if variant:
                    group = previous["group"]
            if group is None:
                group = {"canonical_page_number": number, "source_page_numbers": [], "kind": "exact"}
                groups.append(group)
            group["source_page_numbers"].append(number)
            if variant:
                group["kind"] = "markup_variant"
            seen[digest] = group
            previous = {"number": number, "shape": shape, "content": content, "group": group}
    return {"version": VERSION, "selected_page_count": len(set(page_numbers)),
            "unique_page_count": len(groups), "groups": groups}


def annotate_duplicate_pages(pages: list[dict], index: dict | None) -> None:
    """Attach grouping metadata; prefer a corrected/completed legacy copy."""
    if not index or index.get("version") != VERSION:
        return
    by_number = {p["page_number"]: p for p in pages}
    for group in index.get("groups") or []:
        numbers = group["source_page_numbers"]
        available = [by_number[n] for n in numbers if n in by_number]
        if not available:
            continue
        def priority(page):
            jobs = [page.get("job") or {}, *[x.get("job") or {} for x in page.get("supplemental_jobs") or []]]
            corrected = any("Manual corrections saved." in (j.get("logs") or []) for j in jobs)
            return (not corrected, page.get("status") != "completed", page["page_number"])
        canonical = min(available, key=priority)["page_number"]
        for page in available:
            page.update(source_page_numbers=list(numbers), duplicate_canonical_page=canonical,
                        duplicate_kind=group["kind"] if len(numbers) > 1 else None,
                        duplicate_of_page=canonical if page["page_number"] != canonical else None)
