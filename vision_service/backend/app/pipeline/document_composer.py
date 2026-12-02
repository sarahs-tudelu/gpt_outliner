"""Conservative physical-system joins across plans, elevations and sections."""
from __future__ import annotations

import re
from copy import deepcopy
from typing import Any

from .grid_registration import assign_one_to_one, registration_score
from .link_confidence import add_inferred_dimension_targets, canopy_confidence, document_confidence
from .view_identity import distinct_views, explicit_feature_view, feature_view_family
from .levels import floor_conflict

DOCUMENT_COMPOSITION_VERSION = "document-composer-v9"
AMBIGUOUS_TYPES = frozenset({"wall_borne_ambiguous", "open_frame_canopy", "mixed_support", "unknown", ""})
# Grid-bay overlap needed to join an elevation/section view to a plan outline,
# and the overlap above which the join needs no review on that ground alone.
GRID_MIN_IOU, GRID_STRONG_IOU, GRID_ELEVATION_IOU = 0.5, 0.75, 0.7
# Which view family states each dimension, most authoritative first.
DIMENSION_OWNERS = {"width": ("plan", "elevation", "section"),
                    "projection": ("section", "plan", "elevation"),
                    "fascia": ("section", "elevation", "plan")}


def _dimensions_disagree(values: list[float]) -> bool:
    return bool(values) and max(values) - min(values) > max(6.0, 0.04 * max(values))


def _dimension_conflict(a: dict, b: dict) -> bool:
    """Written dimensions of the same role that disagree veto a geometric join."""
    return any(_dimensions_disagree([a["dimensions"][role]["inches"], b["dimensions"][role]["inches"]])
               for role in ("width", "projection") if role in a["dimensions"] and role in b["dimensions"])


def _system_dimensions(members: list[dict]) -> tuple[dict, dict, bool]:
    """Written dimensions per role from the owning view, plus box-edge estimates.

    Every member view that states a role is compared; disagreement beyond
    drafting tolerance is reported instead of averaged.
    """
    written, estimated, conflict = {}, {}, False
    for role, owners in DIMENSION_OWNERS.items():
        found = sorted(((owners.index(n["drawing_family"]) if n["drawing_family"] in owners else len(owners),
                         0 if n["dimensions"][role].get("source") == "dimension_string" else 1, n)
                        for n in members if role in n["dimensions"]), key=lambda item: item[:2])
        if found:
            best = found[0][2]
            item = best["dimensions"][role]
            disagree = _dimensions_disagree([f[2]["dimensions"][role]["inches"] for f in found])
            conflict |= disagree
            written[role] = {"inches": item["inches"], "text": item.get("text"), "source": item.get("source"),
                             "page_number": best["page_number"], "view_family": best["drawing_family"],
                             "stated_by_views": len(found), "conflict": disagree}
        boxes = sorted(((owners.index(n["drawing_family"]) if n["drawing_family"] in owners else len(owners), n)
                        for n in members if role in n["box_edge"]), key=lambda item: item[0])
        if boxes and role not in written:
            best = boxes[0][1]
            estimated[role] = {"inches": best["box_edge"][role], "source": "box_edge",
                               "page_number": best["page_number"], "view_family": best["drawing_family"]}
    return written, estimated, conflict


def normalize_sheet_code(value: str | None) -> str:
    return re.sub(r"[\s\-_]", "", str(value or "")).upper()


def _diagnostics(feature: dict) -> dict:
    return feature.setdefault("properties", {}).setdefault("diagnostics", {})


def _page_family(page: dict) -> str:
    requested = page.get("view_family") or "auto"
    if requested != "auto":
        return requested
    families = {feature_view_family(feature) for feature in page.get("features") or []}
    return "mixed" if len(families) > 1 else next(iter(families), "elevation")


def _floor_conflict(view: dict, outline: dict) -> bool:
    """Only floors the drawings state can separate an elevation canopy from a plan outline."""
    return floor_conflict(view["floor"], outline["floor"])


def _floor_affinity(view: dict, outline: dict) -> float:
    """Tie-break for canopies stacked in one bay: prefer the outline on the same floor."""
    level = view["floor"].get("level")
    if level is None:
        return 0.0
    plan = outline["floor"]
    if plan.get("level") == level:
        return 0.1
    if plan.get("relation") == "below" and plan.get("plan_level") is not None and level < plan["plan_level"]:
        return 0.05 / max(1.0, plan["plan_level"] - level)
    return 0.0


def _join_plan_stacks(nodes: list[dict], compatible, join, root) -> None:
    """One canopy drawn on several plan sheets (a floor plan, CANOPY BELOW on the
    floors above, the roof plan) becomes one physical canopy.

    Repeats join unless the drawings say they differ: two outlines each stated to be
    at a different floor, or groups that already hold different elevation canopies
    (the elevation decides how many canopies a bay has).
    """
    stacks: dict[str, list[int]] = {}
    for i, node in enumerate(nodes):
        stack = node["stack"]
        if stack and node["drawing_family"] == "plan":
            stacks.setdefault(stack, []).append(i)
    for members in stacks.values():
        for x, i in enumerate(members):
            for j in members[x + 1:]:
                a, b = nodes[i]["floor"], nodes[j]["floor"]
                stated = [f for f in (a, b) if f.get("explicit") and f.get("relation") in {"above", "at"}]
                if len(stated) == 2 and a.get("level") != b.get("level"):
                    continue
                groups = [{root(k) for k, n in enumerate(nodes) if root(k) == root(m) and n["drawing_family"] != "plan"}
                          for m in (i, j)]
                if all(groups) and root(i) != root(j):
                    continue
                if compatible(nodes[i], nodes[j]):
                    join(i, j, "cross_plan_stack", True)


def _join_end_on_views(nodes: list[dict], compatible, join, root) -> None:
    """An elevation of one face shows a canopy on the adjoining face end-on, as a short
    stub at the building corner. Its run along this face equals the plan outline's
    depth on the perpendicular wall. Only views not yet joined to a plan outline are
    considered; each outline takes at most one end-on view per elevation view.
    """
    def has_plan(i: int) -> bool:
        return any(n["drawing_family"] == "plan" for k, n in enumerate(nodes) if root(k) == root(i))

    views: dict[tuple, list[int]] = {}
    for i, n in enumerate(nodes):
        if n["drawing_family"] != "plan" and any(r.get("method") != "canopy_pattern" for r in n["grid"]) and not has_plan(i):
            views.setdefault((n["page_number"], str(n["drawing_view"] or "")), []).append(i)
    outlines = [j for j, n in enumerate(nodes) if n["drawing_family"] == "plan" and n["end_on"]]
    for members in views.values():
        pairs = []
        for i in members:
            for j in outlines:
                if not compatible(nodes[i], nodes[j]) or _floor_conflict(nodes[i], nodes[j]):
                    continue
                score = max((registration_score(a, b) for a in nodes[i]["grid"] for b in nodes[j]["end_on"]
                             if a["plan_page"] == b["plan_page"] and a.get("method") != "canopy_pattern"), default=0.0)
                pairs.append((score, i, j))
        # Canopies along one wall line up end-on: when two outlines fit a stub almost
        # equally, the drawing cannot say which one it is.
        ambiguous = set()
        for i in members:
            fits = [j for score, a, j in pairs if a == i and score >= 0.6]
            if any(registration_score(p, q) >= 0.3 for x, j in enumerate(fits) for k in fits[x + 1:]
                   for p in nodes[j]["end_on"] for q in nodes[k]["end_on"] if p["plan_page"] == q["plan_page"]):
                ambiguous.add(i)
        for _value, i, j in assign_one_to_one([p for p in pairs if p[1] not in ambiguous], 0.6):
            join(j, i, "cross_view_end_on", True)


def _join_grid_bays(nodes: list[dict], compatible, join) -> None:
    """Join views registered onto the same plan grid bay and face side.

    Within one plan sheet, each (sheet, view) of elevations/sections contributes at
    most one canopy per plan outline and vice versa. Two elevation/section views on
    different sheets (overall and enlarged elevations) join only at a higher bay
    overlap and stay in review. Written dimensions that disagree veto any pair.
    """
    for plan_page in sorted({reg["plan_page"] for node in nodes for reg in node["grid"]}):
        def regs(i: int) -> list[dict]:
            return [r for r in nodes[i]["grid"] if r["plan_page"] == plan_page
                    and (r.get("method") != "canopy_pattern" or (r.get("matched") and r.get("target_feature_id")))]

        def pair_regs(i: int, j: int) -> list[tuple[dict, dict]]:
            pairs = []
            for a in regs(i):
                for b in regs(j):
                    pattern_a, pattern_b = a.get("method") == "canopy_pattern", b.get("method") == "canopy_pattern"
                    if pattern_a or pattern_b:
                        if nodes[j]["drawing_family"] == "plan":
                            if a.get("target_feature_id") != nodes[j]["feature_id"]:
                                continue
                        elif not (pattern_a and pattern_b and a["target_feature_id"] == b["target_feature_id"]):
                            continue
                    pairs.append((a, b))
            return pairs

        def score(i: int, j: int) -> float:
            overlap = max((registration_score(a, b) for a, b in pair_regs(i, j)), default=0.0)
            return overlap + _floor_affinity(nodes[i], nodes[j]) if overlap else 0.0

        def eligible(i: int, j: int) -> bool:
            if nodes[j]["drawing_family"] == "plan" and _floor_conflict(nodes[i], nodes[j]):
                return False
            return compatible(nodes[i], nodes[j]) and not _dimension_conflict(nodes[i], nodes[j])

        plans = [i for i, n in enumerate(nodes)
                 if n["page_number"] == plan_page and n["drawing_family"] == "plan" and regs(i)]
        views: dict[tuple, list[int]] = {}
        for i, n in enumerate(nodes):
            if n["page_number"] != plan_page and n["drawing_family"] != "plan" and regs(i):
                views.setdefault((n["page_number"], str(n["drawing_view"] or "")), []).append(i)
        for members in views.values():
            pairs = [(score(i, j), i, j) for i in members for j in plans if eligible(i, j)]
            for value, i, j in assign_one_to_one(pairs, GRID_MIN_IOU):
                # Two shared grid labels always fit exactly, so they cannot vouch for the map.
                shared = min((r.get("shared_labels", 3) for r in regs(i)), default=3)
                # A canopy-pattern placement (no grid) is its own, weaker kind of evidence.
                pattern = any(r.get("method") == "canopy_pattern" for r in regs(i)) and not any(
                    r.get("method") == "grid_row_fit" for r in regs(i))
                join(j, i, "cross_view_pattern" if pattern else "cross_view_grid",
                     value - _floor_affinity(nodes[i], nodes[j]) < GRID_STRONG_IOU or shared < 3)
        keys = sorted(views)
        for x, key_a in enumerate(keys):
            for key_b in keys[x + 1:]:
                if key_a[0] == key_b[0]:
                    continue
                pairs = [(score(i, j), i, j) for i in views[key_a] for j in views[key_b] if eligible(i, j)]
                for value, i, j in assign_one_to_one(pairs, GRID_ELEVATION_IOU):
                    pattern = any(a.get("method") == "canopy_pattern" or b.get("method") == "canopy_pattern"
                                  for a, b in pair_regs(i, j))
                    join(i, j, "cross_view_pattern" if pattern else "cross_view_grid", True)


def _section_details(nodes: list[dict], section_refs: dict[int, dict[int, dict]]) -> dict[str, Any]:
    """One detail per section view: its parts, written dimensions and referencing canopies."""
    views: dict[tuple, list[int]] = {}
    for i, n in enumerate(nodes):
        if n["drawing_family"] == "section":
            views.setdefault((n["page_number"], n["drawing_view"] or n["feature_id"]), []).append(i)
    details, by_node = {}, {}
    for number, ((page, view), members) in enumerate(sorted(views.items(), key=lambda item: (item[0][0], str(item[0][1]))), 1):
        detail_id = f"section-detail-{number:03d}"
        dimensions = {}
        for i in members:
            by_node[i] = detail_id
            _diagnostics(nodes[i]["feature"])["section_detail_id"] = detail_id
            for role in ("projection", "fascia"):
                item = nodes[i]["dimensions"].get(role)
                if item and (role not in dimensions or item.get("source") == "dimension_string"):
                    dimensions[role] = item
        details[detail_id] = {"detail_id": detail_id, "page_number": page, "sheet_code": nodes[members[0]]["sheet_code"],
                              "view": nodes[members[0]]["drawing_view"],
                              "detail_numbers": sorted({d for i in members for d in nodes[i]["details"]}),
                              "feature_ids": [nodes[i]["feature_id"] for i in members],
                              "dimensions": dimensions, "referenced_by": []}
    return {"details": details, "by_node": by_node}


def _typical_dimensions(referenced: list[str], details: dict[str, Any], written: dict) -> tuple[dict, list[str]]:
    """Projection and fascia a canopy shares with its typical section.

    Values come from the sections the canopy references; with no reference, only a
    set whose sections all agree supplies them, marked inferred. The canopy's own
    written value always wins, and disagreement is flagged rather than averaged.
    """
    reasons: list[str] = []
    source_ids = referenced
    inferred = False
    if not source_ids:
        dimensioned = [d for d in details["details"] if details["details"][d]["dimensions"]]
        source_ids, inferred = dimensioned, True
    typical = {}
    for role in ("projection", "fascia"):
        values = [(d, details["details"][d]["dimensions"][role]) for d in source_ids if role in details["details"][d]["dimensions"]]
        if not values:
            continue
        if _dimensions_disagree([item["inches"] for _, item in values]):
            reasons.append("typical_sections_disagree")
            continue
        detail_id, item = values[0]
        if role in written:
            if _dimensions_disagree([written[role]["inches"], item["inches"]]):
                reasons.append("typical_section_conflict")
            continue
        typical[role] = {"inches": item["inches"], "text": item.get("text"),
                         "source": "typical_section_inferred" if inferred else "typical_section",
                         "section_details": [d for d, _ in values]}
    if inferred and typical:
        reasons.append("typical_section_inferred")
    return typical, sorted(set(reasons))


def _repeated_plan_projection(nodes: list[dict], root) -> dict | None:
    """A document-wide assumption from agreeing written depths at distinct plan locations."""
    canopy_groups = {root(i) for i, n in enumerate(nodes)
                     if n["drawing_family"] != "section" and n["feature"]["properties"]["class"] == "canopy"}
    values = [(i, n, n["dimensions"]["projection"]) for i, n in enumerate(nodes)
              if n["drawing_family"] == "plan" and root(i) in canopy_groups
              and (n["dimensions"].get("projection") or {}).get("source") == "dimension_string"]
    if len({root(i) for i, _, _ in values}) < 2:
        return None
    # Repeated depictions of one location on several floor plans do not prove a
    # repeated system. Require two separate outlines in at least one plan view.
    locations = {}
    for i, n, _value in values:
        key = (n["page_number"], n["drawing_view"], (n["view"] or {}).get("id"))
        locations.setdefault(key, []).append((root(i), n["feature"]["properties"].get("bbox_pdf")))
    if not any(a != b and box_a and box_b and
               (box_a[2] <= box_b[0] or box_b[2] <= box_a[0] or box_a[3] <= box_b[1] or box_b[3] <= box_a[1])
               for members in locations.values() for a, box_a in members for b, box_b in members):
        return None
    inches = [item["inches"] for _, _, item in values]
    if any(not isinstance(v, (int, float)) or v <= 0 for v in inches):
        return None
    if max(inches) - min(inches) > max(.5, .01 * min(inches)):
        return None
    return {"inches": inches[0], "text": values[0][2].get("text"),
            "source": "repeated_plan_projection_inferred", "assumption": True,
            "scope": "drawing_set", "rule": "agreeing_written_projections_at_repeated_plan_locations",
            "source_views": [{"page_number": n["page_number"], "feature_id": n["feature_id"],
                              "inches": item["inches"], "text": item.get("text")} for _, n, item in values]}


def compose_document(pages: list[dict[str, Any]], *, document_id: str | None = None) -> dict[str, Any]:
    working = deepcopy(pages)
    nodes = []
    for page in working:
        page["view_family"] = _page_family(page)
        if page.get("duplicate_of_page"):
            # Retain alternate source results for inspection/export, but never
            # add a second inventory entry for the same uploaded drawing.
            page["excluded_from_system_count"] = True
            continue
        eligible = [f for f in page.get("features") or [] if f.get("properties", {}).get("class") in {"canopy", "projection_candidate"}]
        for feature in eligible:
            props, diagnostics = feature["properties"], _diagnostics(feature)
            old_reasons = diagnostics.get("review_reasons") or []
            reasons = [r for r in old_reasons if r not in {"repeated_plan_projection_inferred", "repeated_plan_projection_conflict"}]
            if reasons != old_reasons:
                diagnostics["review_reasons"] = reasons
                diagnostics["needs_review"] = props["needs_review"] = bool(reasons)
            # Inherited values are recomputed, never promoted into a new written
            # source when a saved composition is replayed after an edit.
            if props.get("dimensions"):
                props["dimensions"] = {role: item for role, item in props["dimensions"].items()
                                       if item.get("source") not in {"typical_section", "typical_section_inferred", "repeated_plan_projection_inferred"}}
            face = props.get("face") or diagnostics.get("face")
            faces = {str(face).lower()} if face else {str(v).lower() for v in page.get("faces") or []} if len(eligible) == 1 else set()
            nodes.append({"page": page, "feature": feature, "page_number": int(page["page_number"]),
                          "view_family": feature_view_family(feature, page["view_family"]),
                          "view": explicit_feature_view(feature),
                          "sheet_code": normalize_sheet_code(page.get("sheet_code")) or None,
                          "feature_id": feature.get("id"), "system_type": props.get("system_type") or diagnostics.get("system_type") or "unknown",
                          "faces": sorted(faces), "level": str(diagnostics.get("level") or page.get("level") or "").upper(),
                          "identifiers": set(diagnostics.get("canopy_identifiers") or []),
                          "locations": set(diagnostics.get("canopy_location_identifiers") or []),
                          "type_codes": set(diagnostics.get("canopy_type_identifiers") or []),
                          "building": diagnostics.get("building_id") or page.get("building_id"),
                          "details": set(diagnostics.get("detail_numbers") or []),
                          "grid": list(diagnostics.get("grid_registration") or []),
                          "floor": dict(diagnostics.get("drawing_level") or {}),
                          "end_on": list(diagnostics.get("end_on_registration") or []),
                          "stack": (diagnostics.get("plan_stack") or {}).get("id"),
                          "drawing_view": (diagnostics.get("drawing_view") or {}).get("title"),
                          "drawing_family": diagnostics.get("drawing_family") or feature_view_family(feature, page["view_family"]),
                          "dimensions": dict(props.get("dimensions") or {}),
                          "box_edge": dict(diagnostics.get("box_edge_inches") or {}),
                          "needs_review": bool(props.get("needs_review"))})
    parents = list(range(len(nodes)))
    edges: list[dict] = []

    def root(index: int) -> int:
        while parents[index] != index:
            index = parents[index]
        return index

    def separate(a: dict, b: dict) -> bool:
        # Distinct viewports, or distinct titled views read from the sheet itself.
        return distinct_views(a["view"], b["view"]) or bool(
            a["drawing_view"] and b["drawing_view"] and a["drawing_view"] != b["drawing_view"])

    def compatible(a: dict, b: dict) -> bool:
        return ((a["page_number"] != b["page_number"] or separate(a, b))
                and not (a["level"] and b["level"] and a["level"] != b["level"])
                and not (a["building"] and b["building"] and a["building"] != b["building"])
                and not (a["type_codes"] and b["type_codes"] and a["type_codes"].isdisjoint(b["type_codes"]))
                and ("section" in {a["drawing_family"], b["drawing_family"]}
                     or not (_floor_conflict(a, b) or _floor_conflict(b, a)))
                and not (a["identifiers"] and b["identifiers"] and a["identifiers"].isdisjoint(b["identifiers"])))

    section_refs: dict[int, dict[int, dict[str, Any]]] = {}

    def join(a: int, b: int, method: str, weak: bool = False) -> None:
        # A wall section or detail is shared by every canopy of its type and height:
        # it is referenced, never merged, so it cannot fuse different canopies.
        sections = [k for k in (a, b) if nodes[k]["drawing_family"] == "section"]
        if sections:
            if len(sections) == 1:
                canopy = b if sections[0] == a else a
                section_refs.setdefault(canopy, {}).setdefault(sections[0], {"method": method, "weak": weak})
            return
        ra, rb = root(a), root(b)
        if ra == rb:
            return
        group_a = [node for i, node in enumerate(nodes) if root(i) == ra]
        group_b = [node for i, node in enumerate(nodes) if root(i) == rb]
        same_sheet_pairs = [(left, right) for left in group_a for right in group_b
                            if left["page_number"] == right["page_number"]]
        if same_sheet_pairs and (method not in {"cross_view_identifier", "cross_view_location", "cross_view_callout", "cross_view_grid", "cross_view_pattern", "cross_view_end_on"}
                                 or any(not separate(left, right) for left, right in same_sheet_pairs)):
            return
        if any(_floor_conflict(left, right) or _floor_conflict(right, left)
               or (left["building"] and right["building"] and left["building"] != right["building"])
               or (left["type_codes"] and right["type_codes"] and left["type_codes"].isdisjoint(right["type_codes"]))
               for left in group_a for right in group_b):
            return
        # Check all member levels, including transitive matches.
        levels = {n["level"] for i, n in enumerate(nodes) if root(i) in {ra, rb} and n["level"]}
        if len(levels) > 1:
            return
        identifiers = [n["identifiers"] for i, n in enumerate(nodes) if root(i) in {ra, rb} and n["identifiers"]]
        if any(left.isdisjoint(right) for i, left in enumerate(identifiers) for right in identifiers[i + 1:]):
            return
        parents[rb] = ra
        edges.append({"a": a, "b": b, "method": method, "weak": weak})

    for i, node in enumerate(nodes):
        diag = _diagnostics(node["feature"])
        for j in range(i + 1, len(nodes)):
            other = nodes[j]
            if not compatible(node, other):
                continue
            shared = node["identifiers"] & other["identifiers"]
            unique = {identifier for identifier in shared if all(
                sum(identifier in n["identifiers"] for n in nodes
                    if n["page_number"] == member["page_number"]
                    and not separate(n, member)
                    and not (_floor_conflict(n, member) or _floor_conflict(member, n))) == 1
                for member in (node, other))}
            if unique:
                join(i, j, "cross_view_identifier", bool(diag.get("document_label_weak") or _diagnostics(other["feature"]).get("document_label_weak")))
            shared_locations = node["locations"] & other["locations"]
            unique_locations = {location for location in shared_locations if all(
                sum(location in n["locations"] for n in nodes
                    if n["page_number"] == member["page_number"] and not separate(n, member)
                    and not (_floor_conflict(n, member) or _floor_conflict(member, n))) == 1
                for member in (node, other))}
            if unique_locations:
                # A bay can contain more than one canopy. Keep a marker-only
                # join in review unless its instance identity is corroborated.
                join(i, j, "cross_view_location", True)
        for reference in diag.get("callout_references") or []:
            code = normalize_sheet_code(reference.get("sheet_code"))
            candidates = [j for j, other in enumerate(nodes) if other["sheet_code"] == code and compatible(node, other)]
            detail = str(reference.get("detail_number") or "").upper()
            # A reference to this sheet alone does not identify another drawing.
            candidates = [j for j in candidates if nodes[j]["page_number"] != node["page_number"]
                          or (detail and detail in nodes[j]["details"])]
            if detail:
                exact = [j for j in candidates if detail in nodes[j]["details"]]
                if exact:
                    candidates = exact
                elif any(nodes[j]["details"] for j in candidates):
                    candidates = []
            section_views = {(nodes[j]["page_number"], nodes[j]["drawing_view"]) for j in candidates}
            if len(candidates) > 1 and len(section_views) == 1 and all(nodes[j]["drawing_family"] == "section" for j in candidates):
                for j in candidates:
                    join(i, j, "cross_view_callout", bool(diag.get("document_label_weak")))
                continue
            if len(candidates) == 1:
                join(i, candidates[0], "cross_view_callout", bool(diag.get("document_label_weak") or _diagnostics(nodes[candidates[0]]["feature"]).get("document_label_weak")))
            elif candidates:
                diag["cross_view_ambiguity"] = "referenced_sheet_has_multiple_systems"
        if node["faces"]:
            matches = [j for j, other in enumerate(nodes) if compatible(node, other) and set(node["faces"]) & set(other["faces"])]
            if len(matches) == 1 and sum(bool(set(node["faces"]) & set(n["faces"])) for n in nodes if n["page_number"] == node["page_number"]) == 1:
                join(i, matches[0], "cross_view_face", True)

    _join_grid_bays(nodes, compatible, join)
    _join_end_on_views(nodes, compatible, join, root)
    _join_plan_stacks(nodes, compatible, join, root)

    elevation_indices = [i for i, n in enumerate(nodes) if n["view_family"] == "elevation" and n["feature"]["properties"]["class"] == "canopy"]
    unresolved = [i for i, n in enumerate(nodes) if n["feature"]["properties"]["class"] == "projection_candidate"]
    elevation_groups = {root(i) for i in elevation_indices}
    if len(elevation_groups) == 1 and len(unresolved) == 1:
        target, source = unresolved[0], elevation_indices[0]
        diag = _diagnostics(nodes[target]["feature"])
        if (compatible(nodes[source], nodes[target]) and not diag.get("callout_references") and not nodes[target]["identifiers"]
                and not _floor_conflict(nodes[source], nodes[target])):
            join(source, target, "cross_view_singleton", True)

    details = _section_details(nodes, section_refs)
    for i, refs in section_refs.items():
        props, diag = nodes[i]["feature"]["properties"], _diagnostics(nodes[i]["feature"])
        if props["class"] == "projection_candidate" and any(nodes[j]["feature"]["properties"]["class"] == "canopy" for j in refs):
            # The cut runs through this outline and the section draws a canopy there.
            props["class"] = "canopy"
            diag["identity_state"] = "section_reference"
            diag["identity_sources"] = sorted(set(diag.get("identity_sources") or []) | {"section_reference"})
            diag["review_reasons"] = [r for r in diag.get("review_reasons") or [] if r != "identity_unresolved"]
            props["needs_review"] = diag["needs_review"] = bool(diag["review_reasons"])

    groups: dict[int, list[int]] = {}
    for i in range(len(nodes)):
        groups.setdefault(root(i), []).append(i)
    projection_assumption = _repeated_plan_projection(nodes, root)
    physical, resolutions = [], []
    for members in groups.values():
        if all(nodes[i]["drawing_family"] == "section" for i in members):
            continue  # reported as a section detail, never counted as a canopy
        member_edges = [e for e in edges if e["a"] in members and e["b"] in members]
        sources = [i for i in members if nodes[i]["feature"]["properties"]["class"] == "canopy"]
        if not sources:
            continue
        system_id = f"canopy-system-{len(physical) + 1:03d}"
        types = {nodes[i]["system_type"] for i in sources} - AMBIGUOUS_TYPES
        # A plan candidate's column/moment evidence still informs a confirmed assembly.
        types |= {nodes[i]["system_type"] for i in members if nodes[i]["view_family"] == "plan"} - AMBIGUOUS_TYPES
        # A referenced typical section shows how every canopy of its type is supported.
        types |= {nodes[j]["system_type"] for i in members for j in section_refs.get(i, {})} - AMBIGUOUS_TYPES
        conflict = len(types) > 1 or any(nodes[i]["system_type"] == "mixed_support" for i in members)
        system_type = "mixed_support" if conflict else next(iter(types)) if types else "unknown"
        source_review = any(nodes[i]["needs_review"] for i in sources)
        weak = any(e["weak"] for e in member_edges)
        pattern_unverified = any(e["method"] == "cross_view_pattern" for e in member_edges)
        written, estimated, dimension_conflict = _system_dimensions([nodes[i] for i in members])
        # Plans repeat a canopy on several floors; without an elevation nothing confirms
        # that the repeats are one canopy rather than stacked ones.
        stacked_without_elevation = (any(e["method"] == "cross_plan_stack" for e in member_edges)
                                     and not any(nodes[i]["drawing_family"] != "plan" for i in members))
        referenced = sorted({details["by_node"][j] for i in members for j in section_refs.get(i, {}) if j in details["by_node"]})
        typical, typical_reasons = _typical_dimensions(referenced, details, written)
        if projection_assumption and "projection" not in written:
            projection = typical.get("projection")
            if projection and abs(projection["inches"] - projection_assumption["inches"]) > max(.5, .01 * projection_assumption["inches"]):
                typical_reasons.append("repeated_plan_projection_conflict")
            # A specifically referenced section outranks the document assumption.
            # An unrelated, unreferenced typical detail does not.
            if ((not projection and not (referenced and "typical_sections_disagree" in typical_reasons))
                    or (projection and projection.get("source") == "typical_section_inferred")):
                typical["projection"] = deepcopy(projection_assumption)
                typical_reasons.append("repeated_plan_projection_inferred")
                estimated.pop("projection", None)
                if not any(item.get("source") == "typical_section_inferred" for item in typical.values()):
                    typical_reasons = [r for r in typical_reasons if r != "typical_section_inferred"]
        views = []
        for i in members:
            node, feature = nodes[i], nodes[i]["feature"]
            props, diag = feature["properties"], _diagnostics(feature)
            reasons = list(diag.get("review_reasons") or ["page_flagged"]) if props.get("needs_review") else []
            connected = [e for e in member_edges if i in (e["a"], e["b"])]
            matches = [_summary(nodes[j]) for j in members if j != i]
            if props["class"] == "projection_candidate" and connected:
                props["class"] = "canopy"
                diag["identity_state"] = "cross_view"
                reasons = [r for r in reasons if r != "identity_unresolved"]
                methods = sorted({e["method"] for e in connected})
                diag["identity_sources"] = sorted(set(diag.get("identity_sources") or []) | set(methods))
                resolutions.append({"page_number": node["page_number"], "feature_id": node["feature_id"], "method": methods[0], "matched": matches})
            if len(members) > 1 and system_type != "unknown":
                current = str(props.get("system_type") or diag.get("system_type") or "")
                if current in AMBIGUOUS_TYPES or conflict:
                    diag["page_system_type"] = current
                    props["system_type"] = diag["system_type"] = system_type
                    diag["type_source"] = "cross_view"
                    if not conflict:
                        reasons = [r for r in reasons if r != "type_undetermined"]
            if weak:
                reasons.append("cross_view_weak")
            if pattern_unverified:
                reasons.append("cross_view_pattern_unverified")
            if source_review and len(members) > 1:
                reasons.append("cross_view_source_review")
            if conflict:
                reasons.append("cross_view_support_conflict")
            if dimension_conflict:
                reasons.append("cross_view_dimension_conflict")
            if stacked_without_elevation:
                reasons.append("plan_repeat_unverified")
            reasons.extend(typical_reasons)
            for role, item in typical.items():
                props.setdefault("dimensions", {}).setdefault(role, item)
            if referenced:
                diag["section_details"] = referenced
            diag["canopy_system_id"] = props["canopy_system_id"] = system_id
            diag["cross_view_matches"] = matches
            diag["identity_sources"] = diag.get("identity_sources") or []
            diag["review_reasons"] = sorted(set(reasons))
            diag["needs_review"] = props["needs_review"] = bool(reasons)
            diag["document_composition_version"] = DOCUMENT_COMPOSITION_VERSION
            views.append({**_summary(node), "view_family": node["view_family"], "view_captions": diag.get("view_captions") or [],
                          **({"view_id": node["view"]["id"], "view_bbox_pdf": node["view"]["bbox_pdf"]} if node["view"] else {}),
                          **({"drawing_view": diag["drawing_view"]} if diag.get("drawing_view") else {}),
                          **({"drawing_family": node["drawing_family"]} if diag.get("drawing_family") else {}),
                          **({"dimensions": node["dimensions"]} if node["dimensions"] else {}),
                          **({"grid_bay": node["grid"][0]["bay"], "grid_side": node["grid"][0].get("side")} if node["grid"] else {})})
        for detail_id in referenced:
            details["details"][detail_id]["referenced_by"].append(system_id)
        system_reasons = set(typical_reasons)
        if dimension_conflict:
            system_reasons.add("cross_view_dimension_conflict")
        if conflict:
            system_reasons.add("cross_view_support_conflict")
        if stacked_without_elevation:
            system_reasons.add("plan_repeat_unverified")
        confidence = canopy_confidence(member_edges, system_reasons)
        for i in members:
            _diagnostics(nodes[i]["feature"])["link_confidence"] = confidence
        physical.append({"system_id": system_id, "system_type": system_type, "views": views,
                         "match_methods": sorted({e["method"] for e in member_edges}),
                         "dimensions": written, "dimension_estimates": estimated, "confidence": confidence,
                         "section_details": referenced, "typical_dimensions": typical,
                         "needs_review": any(nodes[i]["feature"]["properties"].get("needs_review") for i in members)})

    systems = [_summary(nodes[i]) for i in elevation_indices]
    # Coverage counts drawn canopy views (elevations, sections, resolved plans); an
    # unresolved plan outline may be a balcony, so it is reported but not counted.
    sizes = {}
    for i in range(len(nodes)):
        sizes[root(i)] = sizes.get(root(i), 0) + 1
    counted = [i for i, n in enumerate(nodes)
               if n["feature"]["properties"]["class"] == "canopy" and n["drawing_family"] != "section"]
    link_confidence = document_confidence(
        physical, len(counted), sum(sizes[root(i)] > 1 for i in counted),
        sum(n["feature"]["properties"]["class"] == "projection_candidate" for n in nodes))
    add_inferred_dimension_targets(link_confidence, physical)
    canopies, candidates = [], []
    for node in nodes:
        props, diag = node["feature"]["properties"], _diagnostics(node["feature"])
        if props["class"] == "projection_candidate":
            diag["cross_view_candidates"] = systems
            diag["needs_review"] = props["needs_review"] = True
        if node["view_family"] == "plan":
            summary = {**_summary(node), "class": props["class"], "system_type": props.get("system_type"), "identity_state": diag.get("identity_state"),
                       "identity_sources": diag.get("identity_sources") or [], "needs_review": bool(props.get("needs_review"))}
            (canopies if props["class"] == "canopy" else candidates).append(summary)
    return {"document_id": document_id, "composition_version": DOCUMENT_COMPOSITION_VERSION, "pages": working,
            "elevation_systems": systems, "plan_canopies": canopies, "projection_candidates": candidates, "resolutions": resolutions,
            "canopy_systems": physical, "section_details": list(details["details"].values()), "link_confidence": link_confidence,
            "projection_assumption": projection_assumption,
            "system_summary": {"physical_canopy_systems": len(physical), "linked_views": sum(len(s["views"]) for s in physical if len(s["views"]) > 1)},
            "summary": {"elevation_systems": len(systems), "plan_canopies": len(canopies), "projection_candidates": len(candidates),
                        "cross_view_resolutions": len(resolutions), "plan_pages": sum(
                            p["view_family"] == "plan" or any(n["page"] is p and n["view_family"] == "plan" for n in nodes)
                            for p in working if not p.get("duplicate_of_page"))}}


def _summary(node: dict) -> dict:
    properties = node["feature"]["properties"]
    return {**{key: node[key] for key in ("page_number", "sheet_code", "feature_id", "faces")},
            "system_type": properties.get("system_type") or node["system_type"],
            "needs_review": bool(properties.get("needs_review"))}
