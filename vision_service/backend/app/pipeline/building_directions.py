"""Page-coordinate north arrows and outward facade directions.

No default north-up assumption. Missing/conflicting arrows leave direction unknown.
"""
from __future__ import annotations

import math
import re

_NAMES = ("north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest")
_FACE = re.compile(r"\b(NORTH\s*EAST|NORTH\s*WEST|SOUTH\s*EAST|SOUTH\s*WEST|NORTH|SOUTH|EAST|WEST)\b", re.I)
_NORMALS = {"top": (0, -1), "bottom": (0, 1), "left": (-1, 0), "right": (1, 0)}


def caption_face(title: str | None) -> str | None:
    title = str(title or "")
    if not re.search(r"\bELEVATION\b", title, re.I):
        return None
    names = {re.sub(r"\s+", "", m[0]).lower() for m in _FACE.finditer(title)}
    return next(iter(names)) if len(names) == 1 else None


def north_arrows(lines: list[dict], primitives: dict) -> list[dict]:
    """Read a labelled arrow with a shaft and a filled or open arrowhead.

    Bare N grid bubbles, compass letters without arrow geometry and text rotation
    alone cannot establish north. Work in the already rotated PDF page frame.
    """
    segments = primitives["segments"]
    arrows = []
    for label in lines:
        if not re.fullmatch(r"N|NORTH|PLAN\s+NORTH|TRUE\s+NORTH", label["text"].strip(), re.I):
            continue
        if label["text"].strip().upper() == "TRUE NORTH":
            continue  # elevation names normally use project/plan north
        box = label["bbox"]
        center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        reach = min(100, max(40, 6 * (box[3] - box[1])))
        nearby = [s for s in segments if min(math.dist(center, s[:2]), math.dist(center, s[2:4])) <= reach]
        choices = []
        for s in nearby:
            a, b = tuple(s[:2]), tuple(s[2:4])
            tip, tail = (a, b) if math.dist(a, center) < math.dist(b, center) else (b, a)
            length = math.dist(tip, tail)
            if not 12 <= length <= 160 or math.dist(tip, center) > reach or math.dist(tail, center) < math.dist(tip, center) + 8:
                continue
            unit = ((tip[0] - tail[0]) / length, (tip[1] - tail[1]) / length)
            wings = []
            for edge in nearby:
                p, q = tuple(edge[:2]), tuple(edge[2:4])
                if math.dist(p, tip) > math.dist(q, tip):
                    p, q = q, p
                dx, dy = q[0] - tip[0], q[1] - tip[1]
                back, cross = -(dx * unit[0] + dy * unit[1]), dx * unit[1] - dy * unit[0]
                if math.dist(p, tip) <= 2 and 2 <= back <= min(25, length * .6) and 1 <= abs(cross) <= back:
                    wings.append(cross)
            head = bool(wings and min(wings) < 0 < max(wings))
            for fill in primitives.get("fills") or []:
                pts = list(set(tuple(p) for p in fill))
                if len(pts) != 3 or min(math.dist(p, tip) for p in pts) > 2:
                    continue
                sides = [(p[0] - tip[0]) * unit[1] - (p[1] - tip[1]) * unit[0] for p in pts]
                backs = [-((p[0] - tip[0]) * unit[0] + (p[1] - tip[1]) * unit[1]) for p in pts]
                head |= min(sides) < -1 and max(sides) > 1 and min(backs) >= -2 and max(backs) >= 2
            if head:
                choices.append(unit)
        if choices and all(a[0] * b[0] + a[1] * b[1] > .98 for a in choices for b in choices):
            arrows.append({"north": [round(v, 6) for v in choices[0]], "bbox": box,
                           "text": label["text"], "source": "labelled_north_arrow"})
    return arrows


def view_north(marks: dict, title: str | None) -> dict | None:
    plan_titles = [v for v in marks.get("view_titles") or [] if re.search(r"\bPLAN\b", v.get("title", ""), re.I)]
    arrows = [a for a in marks.get("north_arrows") or []
              if a.get("view") == title or (not a.get("view") and len(plan_titles) <= 1)]
    if not arrows:
        arrows = [a for a in marks.get("inferred_north") or [] if a.get("view") == title]
    if not arrows or any(sum(x * y for x, y in zip(a["north"], b["north"])) < .98 for a in arrows for b in arrows):
        return None
    return arrows[0]


def north_from_grid_faces(votes: list[dict]) -> dict | None:
    """Two independently named, perpendicular elevations can orient a plan grid.

    A fit needs three shared grid labels; canopy spacing is never used to infer
    the orientation that will later be used to validate that same spacing.
    """
    usable = [v for v in votes if v.get("method") == "grid_row_fit" and v.get("shared_labels", 0) >= 3
              and v.get("side") in _NORMALS and v.get("face") in _NAMES]
    if len({v.get("plan_axis") for v in usable}) < 2 or len({v["face"] for v in usable}) < 2:
        return None
    directions = []
    for vote in usable:
        x, y = _NORMALS[vote["side"]]
        angle = _NAMES.index(vote["face"]) * math.pi / 4
        directions.append((math.cos(angle) * x + math.sin(angle) * y,
                           math.cos(angle) * y - math.sin(angle) * x))
    if any(sum(x * y for x, y in zip(a, b)) < .98 for a in directions for b in directions):
        return None
    sources = list({(v["source_page"], v["title"]): {k: v[k] for k in ("source_page", "title", "face", "side", "shared_labels")}
                    for v in usable}.values())
    return {"north": [round(v, 6) for v in directions[0]], "source": "grid_and_elevation_captions", "source_views": sources}


def wall_face(side: str | None, north: list[float]) -> str | None:
    if side not in _NORMALS:
        return None
    x, y = _NORMALS[side]
    nx, ny = north
    # east is clockwise from north in page coordinates (y increases down).
    angle = math.atan2(x * -ny + y * nx, x * nx + y * ny)
    return _NAMES[round(angle / (math.pi / 4)) % 8]


def pattern_direction(axis: str, face: str, north: list[float]) -> int | None:
    if face not in _NAMES:
        return None
    angle = _NAMES.index(face) * math.pi / 4
    nx, ny = north
    normal = (math.cos(angle) * nx - math.sin(angle) * ny,
              math.cos(angle) * ny + math.sin(angle) * nx)
    right = (normal[1], -normal[0])
    component = right[0 if axis == "x" else 1]
    return (1 if component > 0 else -1) if abs(component) >= .9 else None
