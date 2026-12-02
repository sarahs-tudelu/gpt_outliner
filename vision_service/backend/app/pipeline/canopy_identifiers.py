"""Keep physical marks, location markers and architectural type codes distinct."""
from __future__ import annotations

import re

from .system_context import CANOPY_TEXT, _tag_key

IDENTIFIER = re.compile(r"\b(?:CAN|AW|CN|SS)\s*[-.]\s*\d+[A-Z]?\b", re.I)
_CODE = r"([A-Z0-9]+(?:\s*[./-]\s*[A-Z0-9]+)*)"
TYPE = re.compile(r"\b(?:CANOPY|AWNING|SUNSHADE)\s+(?:TYPE|TYP\.?|CODE)\s*[:#-]?\s*" + _CODE, re.I)
MARK = re.compile(r"\b(?:CANOPY|AWNING|SUNSHADE)\s+(?:(?:MARK|ID|NO\.?)\s*[:#-]?\s*|#\s*)" + _CODE, re.I)
LOCATION = re.compile(r"\b(LOCATION|LOC\.?|GRID|BAY|AXIS)\s*[:#]?\s+" + _CODE, re.I)
_STOP = {"ABOVE", "BELOW", "AT", "LINE", "LINES", "PLAN", "TYP", "OF", "SEE"}


def identifier_evidence(anchors: list[dict], labels: list[dict]) -> dict:
    records = []
    for item in anchors + labels:
        text = str(item.get("text") or "")
        resolved_type = (item.get("kind") == "resolved_keynote_tag"
                         and CANOPY_TEXT.search(str(item.get("resolved_text") or "")))
        explicit_types = {_tag_key(m[1]) for m in TYPE.finditer(text)}
        found = [("type", code) for code in explicit_types]
        found += [("instance", _tag_key(m[1])) for m in MARK.finditer(text)]
        found += [("type" if resolved_type or explicit_types else "instance", _tag_key(m[0]))
                  for m in IDENTIFIER.finditer(text)]
        # A resolved keynote can use a project-specific architectural code (e.g.
        # 10.73.00 or SC-01). Its table describes a type, not one physical canopy.
        if resolved_type and re.fullmatch(_CODE, text.strip(), re.I):
            found.append(("type", _tag_key(text)))
        for match in LOCATION.finditer(text):
            value = match[2].upper()
            if value not in _STOP and any(c.isdigit() for c in value):
                kind = "GRID" if match[1].upper() in {"GRID", "AXIS"} else "BAY" if match[1].upper() == "BAY" else "LOC"
                normalized = re.sub(r"\s*[./-]\s*", "/", value) if kind in {"GRID", "BAY"} else _tag_key(value)
                found.append(("location", kind + ":" + normalized))
        for kind, value in found:
            if value in _STOP:
                continue
            record = {"kind": kind, "value": value, "text": text,
                      "source": item.get("resolution_source") or item.get("source") or "text_anchor",
                      "weak": bool(item.get("weak_anchor") or item.get("source") == "luna_vision")}
            box = item.get("bbox_pdf") or item.get("bbox")
            if box:
                record["bbox_pdf"] = box
            if item.get("binding_method"):
                record["binding_method"] = item["binding_method"]
            if record not in records:
                records.append(record)
    # A resolved type wins over a duplicate, untyped copy of the same PDF label.
    types = {r["value"] for r in records if r["kind"] == "type"}
    records = [r for r in records if r["kind"] != "instance" or r["value"] not in types]
    return {"canopy_identifiers": sorted({r["value"] for r in records if r["kind"] == "instance"}),
            "canopy_type_identifiers": sorted(types),
            "canopy_location_identifiers": sorted({r["value"] for r in records if r["kind"] == "location"}),
            "canopy_identifier_evidence": records}
