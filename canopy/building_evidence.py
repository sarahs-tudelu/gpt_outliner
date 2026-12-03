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


def reference_index(evidence):
    # The model selects a number, then the producer emits the canonical ID.
    # This avoids asking it to format opaque IDs alongside human descriptions.
    inventory = json.dumps(evidence, ensure_ascii=False)
    ids = re.findall(r"(?<![\w/])(?:[1-9]\d*[tg][1-9]\d*/)?[1-9]\d*[tg][1-9]\d*(?![\w/])", inventory)
    targets = [row.get("target") for row in evidence.get("outlines", []) if isinstance(row, dict)]
    return list(dict.fromkeys([*ids, *(target for target in targets if isinstance(target, str))]))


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
    references = reference_index(request.evidence)
    payload = {
        "task": request.kind,
        "source_pages": [
            {"page": page["number"], "sheet": page.get("sheet_code"), "text": page.get("text", "")[:16000]}
            for page in pages
        ],
        "references": request.evidence,
        "reference_index": {str(i): ref for i, ref in enumerate(references, start=1)},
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
