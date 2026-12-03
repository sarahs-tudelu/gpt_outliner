import asyncio
import json
import re
from typing import Literal

from pydantic import Field

from .agents import Agents
from .pdf import image_content, render
from .pdf_worker import run_pdf
from .schemas import Record


class BuildingEvidenceRequest(Record):
    version: Literal[1]
    kind: Literal["envelopes", "openings"]
    pages: list[int] = Field(min_length=1, max_length=8)
    reference_ids: list[str] = Field(max_length=8000)
    evidence: dict


class Height(Record):
    inches: float
    ref: int


class CrossSection(Record):
    shape: int
    span: Height


class Envelope(Record):
    target: int
    viewRef: int
    roof: Literal["flat", "single-slope", "gable", "other"]
    basis: Literal["above-base", "project-level"]
    low: Height
    high: Height | None
    lowSide: Literal["north", "east", "south", "west"] | None
    directionRef: int | None
    northRef: int | None
    crossSection: CrossSection | None
    exhibits: list[int]


class Envelopes(Record):
    envelopes: list[Envelope]


class Opening(Record):
    kind: Literal["door", "window"]
    perimeter: int
    mark: int
    tag: int
    span: int
    levels: int
    datum: int


class InstallationHost(Record):
    work: int
    scopeRef: int
    mark: int


class Openings(Record):
    openings: list[Opening]
    attachments: list[InstallationHost]


def select_pages(indexed, numbers):
    if len(set(numbers)) != len(numbers):
        raise ValueError("Repeated source sheet")
    pages = {page["number"]: page for page in indexed}
    if not all(number in pages for number in numbers):
        raise ValueError("Unknown source sheet")
    return [pages[number] for number in numbers]


def annotate_references(evidence, references):
    """Put the selectable number on the source row it identifies."""
    index = {ref: number for number, ref in enumerate(references, start=1) if ref}
    if not index:
        return evidence
    tokens = "|".join(re.escape(ref) for ref in sorted(index, key=len, reverse=True))
    pattern = re.compile(r"(?<![\w/])(?:" + tokens + r")(?![\w/])")

    def annotate(value):
        if isinstance(value, str):
            return pattern.sub(lambda match: f"REF[{index[match[0]]}]", value)
        if isinstance(value, dict):
            return {key: annotate(child) for key, child in value.items()}
        if isinstance(value, list):
            return [annotate(child) for child in value]
        return value

    return annotate(evidence)


def resolve_record(request, references, result):
    def resolve(index):
        if not isinstance(index, int) or not 1 <= index <= len(references):
            raise ValueError("Invalid source index")
        return references[index - 1]

    wire = result.model_dump(mode="json")
    if request.kind == "openings":
        def resolve_fields(items, fields):
            output = []
            for item in items:
                try:
                    output.append({**item, **{field: resolve(item[field]) for field in fields}})
                except ValueError:
                    continue
            return output
        return {
            "openings": resolve_fields(wire["openings"], ("perimeter", "mark", "tag", "span", "levels", "datum")),
            "attachments": resolve_fields(wire["attachments"], ("scopeRef", "mark")),
        }

    targets = {row["target"]: row for row in request.evidence.get("outlines", [])
               if isinstance(row, dict) and isinstance(row.get("target"), str)}
    vertical = {row["ref"] for row in request.evidence.get("vertical", [])
                if isinstance(row, dict) and isinstance(row.get("ref"), str)}
    envelopes = []
    for entry in wire["envelopes"]:
        try:
            entry["target"] = resolve(entry["target"])
            entry["viewRef"] = resolve(entry["viewRef"])
            host = targets.get(entry["target"], {})
            host_refs = [ref for ref in host.get("refs", []) if isinstance(ref, str)]
            if len(host_refs) == 0 or entry["viewRef"] not in vertical:
                continue
            entry["hostRef"] = host_refs[0]
            entry["exhibits"] = [resolve(index) for index in entry["exhibits"]]
            for key in ("low", "high"):
                if entry[key]:
                    entry[key]["ref"] = resolve(entry[key]["ref"])
            for key in ("northRef", "directionRef"):
                if entry[key] is not None:
                    entry[key] = resolve(entry[key])
            cross_section = entry["crossSection"]
            if cross_section:
                cross_section["shape"] = resolve(cross_section["shape"])
                cross_section["span"]["ref"] = resolve(cross_section["span"]["ref"])
            envelopes.append(entry)
        except ValueError:
            continue
    return {"envelopes": envelopes}


async def read_building_evidence(db, project_id, request, pages):
    # Read identified physical sheets from this extraction. A supplied catalog
    # describes measurable source references; project text is drawing evidence.
    source = db.root / project_id / "source.pdf"
    images = []
    agents = Agents(db, project_id)
    # The model selects a number. The service writes the canonical source ID.
    references = list(dict.fromkeys(request.reference_ids))
    payload = {
        "task": request.kind,
        "source_pages": [
            {"page": page["number"], "sheet": page.get("sheet_code"), "text": page.get("text", "")[:16000]}
            for page in pages
        ],
        "references": annotate_references(request.evidence, references),
    }
    try:
        async with asyncio.timeout(115):
            for page in pages:
                number = page["number"]
                images.append({"type": "input_text", "text": f"Original PDF page {number}"})
                images.append(image_content(await run_pdf(render, source, number, 2400)))
            schema = Envelopes if request.kind == "envelopes" else Openings
            result = await agents.call("building_evidence", schema, payload, images)
    finally:
        await agents.close()
    return {
        "provider": "canopy-atlas",
        "version": request.version,
        "extraction_id": project_id,
        "kind": request.kind,
        "inspected_pages": request.pages,
        **resolve_record(request, references, result),
    }


def validate_request_size(request):
    if len(json.dumps(request.evidence)) > 180_000:
        raise ValueError("Drawing evidence exceeds the review size")
