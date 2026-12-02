"""Model-free page routing: decide when a sheet needs no viewport split at all.

A viewport split only matters when one sheet mixes plan and vertical drawings,
because each detector family must see only its own views. When the title block
names an unambiguous single-family sheet and every drawing title on the sheet
agrees, the whole page goes to that one detector. DETAIL and SECTION sheets are
excluded because they routinely mix horizontal and vertical cuts.
"""
from __future__ import annotations

import re
from typing import Any

import fitz

from .drawing_marks import page_lines, view_titles

RULE_ROUTING_VERSION = "rule-views-v1"
SINGLE_FAMILY_SHEET_TYPES = frozenset({
    "roof_plan", "framing_plan", "foundation_plan", "ceiling_plan", "floor_plan",
    "overhead_plan", "site_plan", "elevation",
})
PLAN_WORD = re.compile(r"\bPLANS?\b", re.I)
VERTICAL_WORD = re.compile(r"\b(?:ELEVATIONS?|SECTIONS?)\b", re.I)


def title_family(title: str) -> str:
    plan, vertical = bool(PLAN_WORD.search(title)), bool(VERTICAL_WORD.search(title))
    if plan != vertical:
        return "plan" if plan else "elevation"
    return "ambiguous"


def single_family_route(page: fitz.Page, routing: dict[str, Any]) -> dict[str, Any] | None:
    """The one detector family for the whole sheet, or None when that is not certain."""
    family = routing.get("view_family")
    if (routing.get("confidence") not in {"high", "medium"} or routing.get("sheet_type") not in SINGLE_FAMILY_SHEET_TYPES
            or list(routing.get("detector_families") or []) != [family]):
        return None
    titles = [t for t in view_titles(page_lines(page), page.rect.width, page.rect.height) if not t["in_title_block"]]
    disagreeing = [t["title"] for t in titles if title_family(t["title"]) != family]
    if disagreeing:
        return None
    return {"version": RULE_ROUTING_VERSION, "family": family, "sheet_type": routing["sheet_type"],
            "evidence": routing.get("evidence"), "view_titles": [t["title"] for t in titles]}
