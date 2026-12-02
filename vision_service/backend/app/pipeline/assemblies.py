from __future__ import annotations

from statistics import mean
from typing import Any

from .coordinates import bbox_area, bbox_from_polygon, bbox_iou, pdf_to_px_bbox, rect_polygon
from .system_context import add_system_context, bbox_distance, bound_canopy_anchors, feature_vetoed, system_view
from .vector_geometry import refine_vector_candidates

FRONT_DECK = "front-canopy-deck"
FRONT_ROD = "front-hanger-rod"
FRONT_BOLT = "front-bolt-connection"
SIDE_DECK = "side-canopy-deck"
SIDE_ROD = "side-hanger-rod"
GENERIC_DECK = "canopy-deck"
GENERIC_ROD = "hangar-rod"
GENERIC_BOLT = "bolt-connection"

FRONT_ASSEMBLY = "front-hanger-rod-canopy"
SIDE_ASSEMBLY = "side-hanger-rod-canopy"
MAX_ASSEMBLIES = 24
DECK_ROLE = "deck"
ROD_ROLE = "rod"
BOLT_ROLE = "bolt"
PART_ROLES = {
    FRONT_DECK: DECK_ROLE,
    SIDE_DECK: DECK_ROLE,
    GENERIC_DECK: DECK_ROLE,
    FRONT_ROD: ROD_ROLE,
    SIDE_ROD: ROD_ROLE,
    GENERIC_ROD: ROD_ROLE,
    "hanger-rod": ROD_ROLE,
    FRONT_BOLT: BOLT_ROLE,
    GENERIC_BOLT: BOLT_ROLE,
    "post": "post",
    "strut": "strut",
    "slat_array": "slat",
    "wall_attachment_section": "wall_attachment",
    "base_plate": "base_plate",
    "grade_line": "grade_line",
    "keynote_tag": "keynote",
    "grid_bubble": "registration",
    "callout_bubble": "reference",
    "downspout": "veto",
    "mech_hanger_rod": "veto",
}


def is_canopy_part_class(class_name: str) -> bool:
    return _part_role(class_name) is not None


def assemble_canopy_parts(
    part_candidates: list[dict[str, Any]],
    bundle: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[str]]:
    parts = [
        candidate
        for candidate in part_candidates
        if candidate.get("source") == "yolo" and is_canopy_part_class(str(candidate.get("vision_class") or ""))
    ]
    if not parts:
        return [], ["YOLO assembly skipped because no canopy part candidates were available."]

    usable = [part for part in parts if not feature_vetoed(part, bundle, parts)]
    front = _feature_assemblies([part for part in usable if not _is_side_part(part)], bundle, parts, view="front")
    side = _feature_assemblies([part for part in usable if _is_side_part(part)], bundle, parts, view="side")
    refined = refine_vector_candidates([*front, *side], bundle)
    assemblies = add_system_context(_nms_assemblies(refined)[:MAX_ASSEMBLIES], bundle, parts)
    review_count = sum(1 for item in assemblies if item.get("needs_review"))
    top_parts = ", ".join(
        f"{part.get('vision_class')}:{float(part.get('score') or 0.0):.3f}"
        for part in sorted(parts, key=lambda item: float(item.get("score") or 0.0), reverse=True)[:5]
    )
    logs = [
        (
            "YOLO part assembly produced "
            f"{len(assemblies)} canopy candidate(s) from {len(parts)} part candidate(s); "
            f"{review_count} need review; {len(parts) - len(usable)} mechanical/downspout feature(s) vetoed. Top parts: {top_parts or 'none'}."
        )
    ]
    return assemblies, logs


def _feature_assemblies(parts: list[dict[str, Any]], bundle: dict[str, Any], all_parts: list[dict[str, Any]], *, view: str) -> list[dict[str, Any]]:
    decks = _parts_by_role(parts, DECK_ROLE)
    rods = _parts_by_role(parts, ROD_ROLE)
    bolts = _parts_by_role(parts, BOLT_ROLE)
    slats = _parts_by_role(parts, "slat")
    # Each projection seed owns its siblings. A rod/post cannot join two nearby systems.
    seeds = list(decks)
    seeds.extend(slat for slat in slats if not any(bbox_iou(slat["bbox_pdf"], deck["bbox_pdf"]) > 0.15 for deck in decks))
    groups = [[seed] for seed in seeds]
    for part in parts:
        if any(part is seed for seed in seeds):
            continue
        role = _part_role(str(part.get("vision_class") or ""))
        eligible = []
        for index, seed in enumerate(seeds):
            if role == ROD_ROLE:
                near = _rod_near_deck(part, seed, view=view)
            elif role in {"post", "strut"}:
                near = _support_below_projection(part, seed)
            elif role == "slat":
                near = bbox_iou(part["bbox_pdf"], seed["bbox_pdf"]) > 0.15
            elif role == "wall_attachment":
                near = _attachment_near_projection(part, seed)
            else:
                near = False
            if near:
                eligible.append((bbox_distance(part["bbox_pdf"], seed["bbox_pdf"]), index))
        if eligible:
            groups[min(eligible)[1]].append(part)
    # Fasteners are confirmation at rod endpoints; base plates confirm post feet.
    for part in [*bolts, *_parts_by_role(parts, "base_plate")]:
        role = _part_role(str(part.get("vision_class") or ""))
        eligible = []
        for index, members in enumerate(groups):
            for member in members:
                member_role = _part_role(str(member.get("vision_class") or ""))
                if (role == BOLT_ROLE and member_role == ROD_ROLE) or (role == "base_plate" and member_role == "post"):
                    box = member["bbox_pdf"]
                    px, py = _bbox_center(part["bbox_pdf"])
                    ends = [(box[0], box[1]), (box[2], box[3])]
                    if role == "base_plate":
                        ends = [((box[0] + box[2]) / 2, box[3])]
                    distance = min(((px - ex) ** 2 + (py - ey) ** 2) ** 0.5 for ex, ey in ends)
                    if distance <= 18.0:
                        eligible.append((distance, index))
        if eligible:
            groups[min(eligible)[1]].append(part)
    # Retain the original deckless rod-composition discovery path, but not isolated rods.
    used = {id(member) for members in groups for member in members}
    for cluster in _rod_clusters([rod for rod in rods if id(rod) not in used]):
        groups.append(cluster)
    anchors = bound_canopy_anchors(seeds, bundle, all_parts)
    assemblies = []
    for index, members in enumerate(groups):
        counts = _role_counts(members)
        seed = members[0]
        has_projection = counts.get("deck") or counts.get("slat")
        if has_projection and not (float(seed.get("score") or 0.0) >= 0.2 or counts.get("rod") or counts.get("post") or counts.get("slat") or index in anchors):
            continue
        label = SIDE_ASSEMBLY if view == "side" else FRONT_ASSEMBLY
        if counts.get("slat"):
            label = "open-frame-canopy"
        elif counts.get("post") and not counts.get("rod"):
            label = "post-supported-canopy"
        elif counts.get("strut") and not counts.get("rod"):
            label = "strut-braced-canopy"
        elif not counts.get("rod"):
            label = "canopy-system"
        assemblies.append(_assembly_candidate(label, members, bundle))
    # A section attachment plus a spatial canopy label can anchor a detail without a deck.
    walls = [wall for wall in _parts_by_role(parts, "wall_attachment") if not any(wall is member for group in groups for member in group)]
    wall_anchors = bound_canopy_anchors(walls, bundle, all_parts)
    for index, wall in enumerate(walls):
        if index in wall_anchors and system_view(wall, bundle) == "section":
            assemblies.append(_assembly_candidate("canopy-system", [wall], bundle))
    return assemblies


def _support_below_projection(part: dict[str, Any], seed: dict[str, Any]) -> bool:
    box, frame = part["bbox_pdf"], seed["bbox_pdf"]
    margin = max(12.0, min(24.0, (frame[3] - frame[1]) * 1.5))
    return (frame[0] - margin <= (box[0] + box[2]) / 2 <= frame[2] + margin
            and abs(box[1] - frame[3]) <= margin and box[3] > frame[3] + 8.0)


def _attachment_near_projection(part: dict[str, Any], seed: dict[str, Any]) -> bool:
    box, frame = part["bbox_pdf"], seed["bbox_pdf"]
    cx, _ = _bbox_center(box)
    return min(abs(cx - frame[0]), abs(cx - frame[2])) <= 24.0 and bbox_distance(box, frame) <= 18.0


def _assembly_candidate(label: str, members: list[dict[str, Any]], bundle: dict[str, Any]) -> dict[str, Any]:
    members = _dedupe_members(members)
    bbox_pdf = _union_bbox(members)
    polygon_pdf = _member_hull(members) or rect_polygon(bbox_pdf)
    bbox_pdf = bbox_from_polygon(polygon_pdf)
    part_counts = _part_counts(members)
    role_counts = _role_counts(members)
    completeness = _completeness(label, role_counts)
    mean_score = mean([float(member.get("score") or 0.0) for member in members]) if members else 0.0
    top_score = max([float(member.get("score") or 0.0) for member in members], default=0.0)
    confidence = max(0.05, min(0.99, 0.12 + 0.62 * completeness + 0.18 * mean_score + 0.08 * top_score))
    needs_review = completeness < (0.78 if label == FRONT_ASSEMBLY else 0.68) or confidence < 0.55

    return {
        "id": "",
        "source": "yolo_assembly",
        "polygon_pdf": polygon_pdf,
        "bbox_pdf": bbox_pdf,
        "bbox_px": pdf_to_px_bbox(bbox_pdf, int(bundle["dpi"])),
        "score": round(confidence, 3),
        "sam_score": 0.0,
        "yolo_score": round(top_score, 3),
        "vector_geometry_score": 0.0,
        "prompts_used": [label],
        "vision_class": label,
        "mask": None,
        "needs_review": needs_review,
        "assembly_diagnostics": {
            "assembly_label": label,
            "assembly_completeness": round(completeness, 3),
            "assembly_mean_part_score": round(mean_score, 3),
            "assembly_top_part_score": round(top_score, 3),
            "assembly_part_count": len(members),
            "assembly_part_counts": part_counts,
            "assembly_role_counts": role_counts,
            "assembly_parts": [_part_summary(member) for member in members],
        },
    }


def _completeness(label: str, counts: dict[str, int]) -> float:
    if counts.get("slat"):
        return min(1.0, 0.65 + (0.25 if counts.get("post") else 0.0) + (0.1 if counts.get("base_plate") else 0.0))
    if counts.get("deck") and (counts.get("post") or counts.get("strut")):
        return min(1.0, 0.65 + (0.2 if counts.get("post", 0) >= 2 else 0.0) + (0.15 if counts.get("base_plate") else 0.0))
    if label == FRONT_ASSEMBLY:
        has_deck = counts.get(DECK_ROLE, 0) > 0
        rod_count = counts.get(ROD_ROLE, 0)
        has_bolt = counts.get(BOLT_ROLE, 0) > 0
        return min(1.0, (0.34 if has_deck else 0.0) + min(0.42, rod_count * 0.16) + (0.24 if has_bolt else 0.0))

    has_deck = counts.get(DECK_ROLE, 0) > 0
    rod_count = counts.get(ROD_ROLE, 0)
    return min(1.0, (0.55 if has_deck else 0.0) + min(0.45, rod_count * 0.35))


def _parts_by_role(parts: list[dict[str, Any]], role: str) -> list[dict[str, Any]]:
    return sorted(
        [part for part in parts if _part_role(str(part.get("vision_class") or "")) == role],
        key=lambda part: float(part.get("score") or 0.0),
        reverse=True,
    )


def _part_role(class_name: str) -> str | None:
    return PART_ROLES.get(class_name)


def _is_side_part(part: dict[str, Any]) -> bool:
    return str(part.get("vision_class") or "") in {SIDE_DECK, SIDE_ROD}


def _part_counts(members: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for member in members:
        key = str(member.get("vision_class") or "unknown")
        counts[key] = counts.get(key, 0) + 1
    return counts


def _role_counts(members: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for member in members:
        key = _part_role(str(member.get("vision_class") or "")) or "unknown"
        counts[key] = counts.get(key, 0) + 1
    return counts


def _part_summary(member: dict[str, Any]) -> dict[str, Any]:
    return {
        "class": member.get("vision_class"),
        "role": _part_role(str(member.get("vision_class") or "")),
        "score": round(float(member.get("score") or 0.0), 3),
        "bbox_pdf": [round(float(value), 2) for value in member.get("bbox_pdf", [])],
    }


def _dedupe_members(members: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deduped: list[dict[str, Any]] = []
    seen: set[tuple[str, tuple[int, int, int, int]]] = set()
    for member in members:
        bbox = tuple(round(float(value) * 100) for value in member.get("bbox_pdf", [0, 0, 0, 0]))
        key = (str(member.get("vision_class")), bbox)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(member)
    return deduped


def _rod_near_deck(rod: dict[str, Any], deck: dict[str, Any], view: str) -> bool:
    deck_bbox = deck["bbox_pdf"]
    rod_bbox = rod["bbox_pdf"]
    deck_width = max(1.0, deck_bbox[2] - deck_bbox[0])
    deck_height = max(1.0, deck_bbox[3] - deck_bbox[1])
    rod_center = _bbox_center(rod_bbox)
    x_margin = max(18.0, deck_width * (0.22 if view == "front" else 0.45))
    y_margin = max(36.0, deck_height * (5.0 if view == "front" else 3.5))
    return (
        deck_bbox[0] - x_margin <= rod_center[0] <= deck_bbox[2] + x_margin
        and _bbox_distance(deck_bbox, rod_bbox) <= y_margin
        and rod_bbox[1] < deck_bbox[1] - 6.0
        and abs(rod_bbox[3] - deck_bbox[1]) <= max(18.0, deck_height * 1.5)
    )


def _rod_clusters(rods: list[dict[str, Any]], min_cluster_size: int = 2) -> list[list[dict[str, Any]]]:
    if not rods:
        return []
    sorted_rods = sorted(rods, key=lambda rod: (_bbox_center(rod["bbox_pdf"])[1], _bbox_center(rod["bbox_pdf"])[0]))
    bands: list[list[dict[str, Any]]] = []
    for rod in sorted_rods:
        cy = _bbox_center(rod["bbox_pdf"])[1]
        for band in bands:
            band_cy = mean([_bbox_center(item["bbox_pdf"])[1] for item in band])
            if abs(cy - band_cy) <= 80.0:
                band.append(rod)
                break
        else:
            bands.append([rod])

    clusters: list[list[dict[str, Any]]] = []
    for band in bands:
        row = sorted(band, key=lambda rod: _bbox_center(rod["bbox_pdf"])[0])
        current: list[dict[str, Any]] = []
        previous_x: float | None = None
        for rod in row:
            cx = _bbox_center(rod["bbox_pdf"])[0]
            if previous_x is not None and cx - previous_x > 260.0 and len(current) >= min_cluster_size:
                clusters.append(current)
                current = []
            current.append(rod)
            previous_x = cx
        if len(current) >= min_cluster_size:
            clusters.append(current)
    return clusters


def _overlaps_existing(members: list[dict[str, Any]], assemblies: list[dict[str, Any]]) -> bool:
    if not assemblies:
        return False
    bbox = _union_bbox(members)
    center = _bbox_center(bbox)
    return any(
        bbox_iou(bbox, assembly["bbox_pdf"]) > 0.25 or _center_in_bbox(center, assembly["bbox_pdf"])
        for assembly in assemblies
    )


def _nms_assemblies(assemblies: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = sorted(
        assemblies,
        key=lambda item: (
            item.get("score", 0),
            item.get("assembly_diagnostics", {}).get("assembly_completeness", 0),
            bbox_area(item["bbox_pdf"]),
        ),
        reverse=True,
    )
    kept: list[dict[str, Any]] = []
    for assembly in ordered:
        if all(bbox_iou(assembly["bbox_pdf"], other["bbox_pdf"]) < 0.35 for other in kept):
            kept.append(assembly)
    return kept


def _member_hull(members: list[dict[str, Any]]) -> list[list[float]]:
    points: list[tuple[float, float]] = []
    for member in members:
        polygon = member.get("polygon_pdf") or rect_polygon(member["bbox_pdf"])
        for point in polygon:
            points.append((float(point[0]), float(point[1])))
    hull = _convex_hull(points)
    if len(hull) < 3:
        return []
    result = [[x, y] for x, y in hull]
    if result[0] != result[-1]:
        result.append(result[0])
    return result


def _convex_hull(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    unique = sorted(set(points))
    if len(unique) <= 1:
        return unique

    def cross(origin: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - origin[0]) * (b[1] - origin[1]) - (a[1] - origin[1]) * (b[0] - origin[0])

    lower: list[tuple[float, float]] = []
    for point in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)

    upper: list[tuple[float, float]] = []
    for point in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)

    return lower[:-1] + upper[:-1]


def _union_bbox(members: list[dict[str, Any]]) -> list[float]:
    boxes = [member["bbox_pdf"] if isinstance(member, dict) else member for member in members]
    return [
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    ]


def _bbox_center(bbox: list[float]) -> tuple[float, float]:
    return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)


def _center_in_bbox(center: tuple[float, float], bbox: list[float]) -> bool:
    return bbox[0] <= center[0] <= bbox[2] and bbox[1] <= center[1] <= bbox[3]


def _expand_bbox(bbox: list[float], x_fraction: float, y_fraction: float, minimum: float) -> list[float]:
    width = max(1.0, bbox[2] - bbox[0])
    height = max(1.0, bbox[3] - bbox[1])
    pad_x = max(minimum, width * x_fraction)
    pad_y = max(minimum, height * y_fraction)
    return [bbox[0] - pad_x, bbox[1] - pad_y, bbox[2] + pad_x, bbox[3] + pad_y]


def _bbox_distance(a: list[float], b: list[float]) -> float:
    dx = max(a[0] - b[2], b[0] - a[2], 0.0)
    dy = max(a[1] - b[3], b[1] - a[3], 0.0)
    return (dx * dx + dy * dy) ** 0.5


def _front_search_distance(bbox: list[float]) -> float:
    return max(60.0, (bbox[3] - bbox[1]) * 2.0)


def _side_search_distance(bbox: list[float]) -> float:
    return max(45.0, (bbox[3] - bbox[1]) * 1.5)
