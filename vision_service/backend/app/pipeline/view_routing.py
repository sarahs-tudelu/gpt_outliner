"""Route a rendered page to the elevation or plan detector family from sheet text.

The phrase table mirrors ``src/prep/sheet_index.SHEET_TYPES`` so that labeling-time
routing and inference-time routing agree. Title-block lines are consulted first,
then any page text line. Nothing here creates detections; routing only decides
which detector family and assembly rules a page is allowed to use.
"""
from __future__ import annotations

import re
from typing import Any

VIEW_ROUTING_VERSION = "sheet-text-routing-v5"

SHEET_TYPE_PHRASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("roof_plan", ("roof plan", "roof layout")),
    ("framing_plan", (
        "framing plan", "framing layout", "floor framing", "roof framing",
        "canopy framing", "steel framing plan",
    )),
    ("foundation_plan", ("foundation plan", "footing plan", "foundation layout")),
    ("ceiling_plan", ("reflected ceiling plan", "ceiling plan", "rcp plan")),
    ("floor_plan", ("floor plan", "floorplan", "floor construction plan", "office plan", "enlarged plan", "life safety plan", "demolition plan", "finish plan")),
    ("overhead_plan", ("overhead plan", "canopy plan", "plan view", "top view", "birds eye")),
    ("elevation", (
        "exterior elevation", "building elevation", "interior elevation", "elevations",
        "north elevation", "south elevation", "east elevation", "west elevation",
        "front elevation", "rear elevation", "side elevation",
    )),
    ("section", (
        "building section", "wall section", "canopy section", "cross section",
        "longitudinal section", "sections",
    )),
    ("detail", (
        "canopy detail", "architectural detail", "structural detail", "connection detail",
        "base plate detail", "post detail", "steel detail", "support detail",
        "mechanical detail", "typical detail", "details",
    )),
    ("schedule", ("schedule",)),
    ("site_plan", ("site plan", "civil site")),
    ("mep", ("mechanical", "electrical", "plumbing", "hvac")),
    ("general", ("general notes", "cover sheet", "sheet index")),
)

PLAN_SHEET_TYPES = frozenset({
    "floor_plan", "roof_plan", "ceiling_plan", "framing_plan", "foundation_plan",
    "site_plan", "overhead_plan",
})
ELEVATION_SHEET_TYPES = frozenset({"elevation", "section", "detail"})
REFERENCE_PREFIXES = ("refer to ", "see ", "see detail", "see sheet", "per detail", "match line")
REFERENCE_TEXT = re.compile(
    r"\b(?:refer\s+to\b|see\b|per\s+(?:detail|plan)|ref(?:erence)?\s*[:.]|re\s*:)"
    r"|\b(?:drawings?|plans?|details?|schedules?|elevations?)\s+for\b"
    r"|\bfor\s+(?:additional|more)\s+(?:information|details)\b"
    r"|\b(?:provide|install|remove|coordinate|consult|required|maintain|verify)\b"
    r"|\b(?:field\s+with|framing\s+below|details\s+and\s+calculations)\b"
    r"|^(?:and|with|to)\s+", re.I,
)
TITLE_BLOCK_X_FRACTION = 0.68
TITLE_BLOCK_Y_FRACTION = 0.76
CAPTION_NOTE_TEXT = re.compile(
    r"\b(?:notes?|key\s*notes?|legends?|references?|schedules?|shall|must|unless|are|is|was|were)\b"
    r"|\b(?:to\s+be|as\s+(?:shown|noted)|refers?\s+to)\b", re.I,
)
SYMBOL_LEGEND_LABEL = re.compile(
    r"^(?:drawing location|keyed note|window tag|wall tag|door tag|room name(?: & number)?)$", re.I,
)
WRAPPED_REFERENCE_END = re.compile(
    r"\b(?:see(?:\s+(?:reflected|roof|floor|ceiling|framing|foundation|finish))?"
    r"|refer(?:\s+to)?)[\s:;,.-]*$", re.I,
)
INDEX_HEADING = re.compile(r"^(?:(?:drawing|sheet)\s+(?:index|list)|index\s+of\s+(?:drawings|sheets))$", re.I)
INDEX_SHEET_CODE = r"[A-Z]{1,3}\s*[-.]?\s*\d{1,3}(?:\.\d{1,3}){0,2}[A-Z]?"


def family_for_sheet_type(sheet_type: str | None, default_family: str = "elevation") -> str:
    if sheet_type in PLAN_SHEET_TYPES:
        return "plan"
    if sheet_type in ELEVATION_SHEET_TYPES:
        return "elevation"
    return default_family


def _sheet_types_in_line(line: str) -> list[tuple[str, str]]:
    compact = re.sub(r"\s+", " ", str(line or "")).strip()
    normalized = compact.lower().strip(" .:-_")
    if (not normalized or len(normalized) > 140 or normalized.startswith(REFERENCE_PREFIXES)
            or REFERENCE_TEXT.search(normalized)):
        return []
    return [(sheet_type, compact[:240]) for sheet_type, phrases in SHEET_TYPE_PHRASES
            if any(re.search(r"(?<!\w)" + re.escape(phrase) + r"s?(?!\w)", normalized) for phrase in phrases)]


def _sheet_type_from_lines(lines: list[str]) -> tuple[str, str] | None:
    # Title blocks list the sheet title last; scan bottom-up like the prep router.
    for line in reversed(lines):
        matches = _sheet_types_in_line(line)
        if matches:
            return matches[0]
    return None


def _ordered_texts(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        (entry for entry in entries if entry.get("bbox") and entry.get("text")),
        key=lambda entry: (float(entry["bbox"][1]), float(entry["bbox"][0])),
    )


def _with_detector_families(routing: dict[str, Any], texts: list[dict[str, Any]]) -> dict[str, Any]:
    """Keep the primary sheet route and retain evidence of another drawing family."""
    evidence = []
    index_entries = _sheet_index_entries(texts)
    for entry in texts:
        text = str(entry["text"])
        if (len(text) > 100 or CAPTION_NOTE_TEXT.search(text)
                or re.fullmatch(r"[\W\d]*(?:details?|sections?)[\W\d]*", text, re.I)):
            continue
        if (id(entry) in index_entries or _wrapped_reference_caption(entry, texts)
                or _symbol_legend_caption(entry, texts)):
            continue
        seen = set()
        for sheet_type, caption in _sheet_types_in_line(text):
            family = family_for_sheet_type(sheet_type, "other")
            if family != "other" and family not in seen:
                seen.add(family)
                evidence.append({"family": family, "text": caption, "bbox_pdf": entry["bbox"]})
    primary = routing["view_family"]
    families = [primary, *sorted({row["family"] for row in evidence} - {primary})]
    return {**routing, "detector_families": families, "detector_family_evidence": evidence[:32]}


def _wrapped_reference_caption(entry: dict[str, Any], texts: list[dict[str, Any]]) -> bool:
    """Recognize a caption-like continuation immediately below a SEE/REFER line."""
    x0, y0, _, y1 = entry["bbox"]
    height = max(1.0, y1 - y0)
    for other in texts:
        if other is entry or not WRAPPED_REFERENCE_END.search(str(other["text"])):
            continue
        ox0, oy0, _, oy1 = other["bbox"]
        other_height = max(1.0, oy1 - oy0)
        if (oy0 < y0 and .67 <= other_height / height <= 1.5
                and abs(x0 - ox0) <= height and -.25 * height <= y0 - oy1 <= .75 * height):
            return True
    return False


def _sheet_index_entries(texts: list[dict[str, Any]]) -> set[int]:
    """Find adjacent sheet-code/title rows under an explicit index heading.

    A heading alone does not suppress drawings elsewhere on a mixed sheet.
    These exclusions affect supplemental caption evidence, not the primary route.
    """
    if not any(INDEX_HEADING.fullmatch(str(entry["text"]).strip(" .:")) for entry in texts):
        return set()
    codes = [entry for entry in texts if re.fullmatch(INDEX_SHEET_CODE, str(entry["text"]).strip(), re.I)]
    rows = []
    for entry in texts:
        if re.match(r"^" + INDEX_SHEET_CODE + r"\s+\S", str(entry["text"]).strip(), re.I):
            rows.append(entry)
            continue
        x0, y0, _, y1 = entry["bbox"]
        height = max(1.0, y1 - y0)
        for code in codes:
            _, cy0, cx1, cy1 = code["bbox"]
            if (0 <= x0 - cx1 <= 12 * height and .67 <= (cy1 - cy0) / height <= 1.5
                    and abs((y0 + y1) - (cy0 + cy1)) <= height):
                rows.append(entry)
                break
    return {id(entry) for entry in rows if any(
        other is not entry
        and abs(entry["bbox"][0] - other["bbox"][0]) <= max(1.0, entry["bbox"][3] - entry["bbox"][1])
        and 0 < abs(entry["bbox"][1] - other["bbox"][1]) <= 3 * max(1.0, entry["bbox"][3] - entry["bbox"][1])
        and .67 <= (other["bbox"][3] - other["bbox"][1]) / max(1.0, entry["bbox"][3] - entry["bbox"][1]) <= 1.5
        for other in rows)}


def _symbol_legend_caption(entry: dict[str, Any], texts: list[dict[str, Any]]) -> bool:
    """Exclude view-symbol descriptions beside matching legend labels.

    Equal text height, aligned starts and a nearby legend-only label distinguish
    these from actual view captions elsewhere on the same sheet. This does not
    invent viewport boundaries or affect the primary sheet classification.
    """
    x0, y0, _, y1 = entry["bbox"]
    height = max(1.0, y1 - y0)
    for other in texts:
        if not SYMBOL_LEGEND_LABEL.fullmatch(str(other["text"]).strip(" .:")):
            continue
        ox0, oy0, _, oy1 = other["bbox"]
        other_height = max(1.0, oy1 - oy0)
        if (.67 <= other_height / height <= 1.5 and abs(x0 - ox0) <= 2 * height
                and max(0, oy0-y1, y0-oy1) <= 14 * height):
            return True
    return False


def classify_view_family(
    bundle: dict[str, Any],
    requested: str = "auto",
    *,
    default_family: str = "elevation",
) -> dict[str, Any]:
    """Return the view family for one rendered page and how it was decided."""

    if requested in {"elevation", "plan"}:
        return {
            "version": VIEW_ROUTING_VERSION, "view_family": requested, "sheet_type": None,
            "source": "job_config", "evidence": "", "confidence": "high",
            "detector_families": [requested], "detector_family_evidence": [],
        }
    width = float(bundle.get("page_width") or 0.0)
    height = float(bundle.get("page_height") or 0.0)
    texts = _ordered_texts(list(bundle.get("texts") or []))
    title_block = [
        entry for entry in texts
        if width and height
        and (float(entry["bbox"][0]) >= width * TITLE_BLOCK_X_FRACTION
             or float(entry["bbox"][1]) >= height * TITLE_BLOCK_Y_FRACTION)
    ]
    for source, entries, confidence in (
        ("title_block", title_block, "high"),
        ("page_text_title_line", texts, "medium"),
    ):
        classified = _sheet_type_from_lines([str(entry["text"]) for entry in entries])
        if classified is None:
            continue
        sheet_type, evidence = classified
        family = family_for_sheet_type(sheet_type, default_family)
        return _with_detector_families({
            "version": VIEW_ROUTING_VERSION, "view_family": family, "sheet_type": sheet_type,
            "source": source, "evidence": evidence,
            "confidence": confidence if family_for_sheet_type(sheet_type, "other") != "other" else "low",
        }, texts)
    return _with_detector_families({
        "version": VIEW_ROUTING_VERSION, "view_family": default_family, "sheet_type": None,
        "source": "default", "evidence": "", "confidence": "low",
    }, texts)
