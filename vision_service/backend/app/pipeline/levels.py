"""Building levels: which floor a plan shows and which floor a canopy sits on.

All plans of a building share one column grid, so a canopy drawn in the same bay
on several plans is either one canopy repeated or several canopies stacked. The
drawings say which: plans name their floor, notes say CANOPY ABOVE / BELOW, and
elevations draw every canopy against labelled floor datums. Levels are ordinals
(basement -1, first 1, second 2, ..., roof 99); nothing here reads heights.
"""
from __future__ import annotations

import re
from typing import Any

LEVELS_VERSION = "levels-v2"
ROOF = 99
_ORDINAL_WORDS = {
    "FIRST": 1, "1ST": 1, "GROUND": 1, "MAIN": 1, "STREET": 1,
    "SECOND": 2, "2ND": 2, "THIRD": 3, "3RD": 3, "FOURTH": 4, "4TH": 4, "FIFTH": 5, "5TH": 5,
    "SIXTH": 6, "6TH": 6, "SEVENTH": 7, "7TH": 7, "EIGHTH": 8, "8TH": 8, "NINTH": 9, "9TH": 9, "TENTH": 10, "10TH": 10,
}
FLOOR_NAME = re.compile(r"\b(" + "|".join(_ORDINAL_WORDS) + r")\s+(?:FLOOR|LEVEL|STORY|STOREY)\b", re.I)
LEVEL_NUMBER = re.compile(r"\b(?:LEVEL|LVL|FLOOR)\s*(\d{1,2})\b|\bL(\d{1,2})\b", re.I)
BASEMENT = re.compile(r"\b(?:BASEMENT|CELLAR|LOWER\s+LEVEL)\b", re.I)
MEZZANINE = re.compile(r"\bMEZZ(?:ANINE)?\b", re.I)
ROOF_WORD = re.compile(r"\bROOF\b", re.I)
CANOPY_WORD = re.compile(r"\b(?:CANOP(?:Y|IES)|AWNINGS?|MARQUEE|SUNSHADES?|PERGOLA|TRELLIS)\b", re.I)
ABOVE_WORD = re.compile(r"\b(?:ABOVE|OVER(?:HEAD)?)\b", re.I)
BELOW_WORD = re.compile(r"\b(?:BELOW|UNDER)\b", re.I)


def level_ordinal(text: str) -> float | None:
    """Ordinal of a named building level, or None when the text names none."""
    if match := FLOOR_NAME.search(text):
        return float(_ORDINAL_WORDS[match.group(1).upper()])
    if match := LEVEL_NUMBER.search(text):
        return float(match.group(1) or match.group(2))
    if BASEMENT.search(text):
        return -1.0
    if MEZZANINE.search(text):
        return 1.5
    if ROOF_WORD.search(text):
        return float(ROOF)
    return None


def plan_level(titles: list[str]) -> float | None:
    """The floor a plan view shows; conflicting titles leave it unknown."""
    found = {level for title in titles if (level := level_ordinal(title)) is not None}
    return found.pop() if len(found) == 1 else None


def canopy_relation(text: str) -> str | None:
    """``above``/``below`` for notes such as LINE OF CANOPY ABOVE or CANOPY BELOW."""
    if not CANOPY_WORD.search(text):
        return None
    above, below = bool(ABOVE_WORD.search(text)), bool(BELOW_WORD.search(text))
    return "above" if above and not below else "below" if below and not above else None


def canopy_notes(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"text": line["text"], "bbox": [round(v, 2) for v in line["bbox"]], "relation": relation}
            for line in lines if (relation := canopy_relation(line["text"]))]


def level_datums(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Floor datum labels drawn on elevations and sections (e.g. SECOND FLOOR 12'-0")."""
    datums = []
    joined = []
    for line in lines:
        # Many CAD exports split SECOND / FLOOR into separate text lines.
        # Reconstruct only adjacent, aligned labels, never distant notes.
        if line["text"].strip().upper() not in {*_ORDINAL_WORDS, "LEVEL", "FLOOR", "LVL"}:
            continue
        a = line["bbox"]
        h = max(1, a[3] - a[1])
        candidates = [other for other in lines if other is not line
                      and re.fullmatch(r"FLOOR|LEVEL|STORY|STOREY|\d{1,2}", other["text"].strip(), re.I)
                      and -0.2 * h <= other["bbox"][1] - a[3] <= h
                      and min(a[2], other["bbox"][2]) > max(a[0], other["bbox"][0])
                      and abs(a[0] - other["bbox"][0]) <= 2 * h]
        if len(candidates) == 1:
            b = candidates[0]
            joined.append({"text": line["text"] + " " + b["text"],
                           "bbox": [min(a[0], b["bbox"][0]), a[1], max(a[2], b["bbox"][2]), b["bbox"][3]]})
    for line in lines + joined:
        text = line["text"]
        if len(text) > 60 or re.search(r"\b(?:PLAN|PARAPET|BEARING|ABOVE|BELOW|CANOPY|NOTE)\b", text, re.I):
            continue
        level = level_ordinal(text)
        if level is None:
            continue
        datums.append({"text": text, "level": level, "y": round(line["bbox"][3], 2),
                       "x": [round(line["bbox"][0], 2), round(line["bbox"][2], 2)]})
    return datums


def canopy_level_from_datums(bbox: list[float], datums: list[dict[str, Any]]) -> float | None:
    """The floor a drawn canopy stands over: the nearest floor datum at or below its underside."""
    underside = bbox[3]
    floors = [d for d in datums if d["level"] != ROOF and d["y"] >= underside - 2.0]
    if not floors:
        return None
    return min(floors, key=lambda d: d["y"])["level"]


def floor_conflict(seen: dict, plan: dict) -> bool:
    """Stated floors veto links; plan titles constrain proven vertical ambiguity.

    A floor plan can show its overhead canopy up to the next floor datum. Without
    a canopy-above/below note it is not an exact mounting-height statement.
    """
    if not seen.get("explicit") or seen.get("level") is None:
        return False
    if plan.get("explicit"):
        if plan.get("relation") == "below":
            return plan.get("plan_level") is not None and seen["level"] >= plan["plan_level"]
        return plan.get("level") is not None and seen["level"] != plan["level"]
    if len(seen.get("stacked_levels") or []) > 1 and plan.get("plan_level") is not None:
        base = plan["plan_level"]
        return not base <= seen["level"] <= base + 1
    return False
