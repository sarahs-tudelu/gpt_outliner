from copy import deepcopy
import itertools
import json
import random
from pathlib import Path

import numpy as np
import pytest

from app.pipeline.building_directions import caption_face, north_arrows, pattern_direction, view_north, wall_face, north_from_grid_faces
from app.pipeline.canopy_identifiers import identifier_evidence
from app.pipeline.document_composer import compose_document
from app.pipeline.document_context import enrich_page_features
from app.pipeline.drawing_evidence import _pattern_registrations, apply_drawing_evidence
from app.pipeline.levels import level_datums
from test_plan_levels import _node, _pages, _reg, _systems


def feature(fid, page, family="plan", *, level=None, location=None, code=None, identity=None, projection=None):
    n = _node(fid, page, family, "canopy", floor=level)
    d = n["properties"]["diagnostics"]
    for key, value in (("canopy_location_identifiers", location), ("canopy_type_identifiers", code), ("canopy_identifiers", identity)):
        if value:
            d[key] = [value]
    if projection is not None:
        n["properties"]["dimensions"] = {"projection": {"inches": projection, "source": "dimension_string", "text": str(projection)}}
    return n


def test_type_keynotes_are_not_instance_identifiers():
    result = identifier_evidence([
        {"text": "CAN-1", "kind": "resolved_keynote_tag", "resolved_text": "PREFABRICATED CANOPY", "resolution_source": "drawing_set_table"},
        {"text": "10.73.00", "kind": "resolved_keynote_tag", "resolved_text": "METAL CANOPY"},
    ], [{"text": "CAN-1"}, {"text": "CANOPY TYPE SC-01"}, {"text": "CANOPY MARK C12; LOCATION L-07; GRID A/3"}])
    assert result["canopy_identifiers"] == ["C12"]
    assert set(result["canopy_type_identifiers"]) == {"CAN1", "107300", "SC01"}
    assert set(result["canopy_location_identifiers"]) == {"LOC:L07", "GRID:A/3"}
    assert all(r.get("source") for r in result["canopy_identifier_evidence"])


def test_local_location_labels_bind_only_to_the_closest_canopy():
    a, b = feature("a", 1), feature("b", 1)
    a["properties"]["bbox_pdf"] = [10, 10, 60, 30]
    b["properties"]["bbox_pdf"] = [200, 10, 250, 30]
    page = {"features": [a, b], "labels": [{"text": "LOCATION C-17", "bbox": [12, 31, 70, 40]}]}
    enrich_page_features(page)
    assert a["properties"]["diagnostics"]["canopy_location_identifiers"] == ["LOC:C17"]
    assert b["properties"]["diagnostics"]["canopy_location_identifiers"] == []


def test_location_and_type_match_but_type_alone_never_merges_canopies():
    p = feature("p", 1, location="LOC:C1", code="SC01")
    e = feature("e", 2, "elevation", location="LOC:C1", code="SC01")
    extra = feature("extra", 3, "elevation", code="SC01")
    result = compose_document(_pages({1: ("plan", [p]), 2: ("elevation", [e]), 3: ("elevation", [extra])}))
    assert _systems(result) == [[(1, "p"), (2, "e")], [(3, "extra")]]
    assert result["canopy_systems"][0]["confidence"]["score"] < .6
    e["properties"]["diagnostics"]["canopy_type_identifiers"] = ["SC02"]
    assert len(compose_document(_pages({1: ("plan", [p]), 2: ("elevation", [e])}))["canopy_systems"]) == 2


def test_duplicated_location_marker_cannot_identify_one_canopy():
    result = compose_document(_pages({1: ("plan", [feature("p1", 1, location="GRID:A3"), feature("p2", 1, location="GRID:A3")]),
                                      2: ("elevation", [feature("e", 2, "elevation", location="GRID:A3")])}))
    assert len(result["canopy_systems"]) == 3


def test_floor_conflicts_veto_identifiers_and_transitive_bridges():
    low = {"level": 1, "relation": "at", "explicit": True}
    high = {"level": 5, "relation": "at", "explicit": True}
    a = feature("a", 1, "elevation", identity="CAN1", level=low)
    bridge = feature("bridge", 2, "plan", identity="CAN1")
    b = feature("b", 3, "elevation", identity="CAN1", level=high)
    result = compose_document(_pages({1: ("elevation", [a]), 2: ("plan", [bridge]), 3: ("elevation", [b])}))
    assert _systems(result) == [[(1, "a"), (2, "bridge")], [(3, "b")]]


def test_instance_codes_are_scoped_to_distinct_native_views_and_stated_floors():
    plan = feature("p", 1, identity="CAN1", level={"level": 1, "explicit": True})
    e = feature("e", 1, "elevation", identity="CAN1", level={"level": 1, "explicit": True})
    upper = feature("upper", 1, "elevation", identity="CAN1", level={"level": 5, "explicit": True})
    plan["properties"]["diagnostics"]["drawing_view"] = {"title": "FIRST FLOOR PLAN"}
    for n in (e, upper):
        n["properties"]["diagnostics"]["drawing_view"] = {"title": "SOUTH ELEVATION"}
    result = compose_document(_pages({1: ("mixed", [plan, e, upper])}))
    assert _systems(result) == [[(1, "e"), (1, "p")], [(1, "upper")]]


def test_plan_title_discriminates_stacked_canopies_without_exact_mounting_claim():
    p = feature("p", 1, level={"plan_level": 1, "level": 1, "relation": "at", "explicit": False})
    e = feature("e", 2, "elevation", level={"level": 5, "explicit": True, "stacked_levels": [2, 5]})
    for n in (p, e):
        n["properties"]["diagnostics"]["grid_registration"] = [_reg(1)]
    assert len(compose_document(_pages({1: ("plan", [p]), 2: ("elevation", [e])}))["canopy_systems"]) == 2
    e["properties"]["diagnostics"]["drawing_level"]["level"] = 2
    assert len(compose_document(_pages({1: ("plan", [p]), 2: ("elevation", [e])}))["canopy_systems"]) == 1


def test_split_floor_labels_and_relative_notes():
    lines = [{"text": "SECOND", "bbox": [100, 60, 135, 70]}, {"text": "FLOOR", "bbox": [100, 71, 130, 81]},
             {"text": "PENTHOUSE ROOF IS 16'-7 ABOVE 5TH FLOOR", "bbox": [10, 10, 250, 20]},
             {"text": "THIRD", "bbox": [100, 30, 130, 40]}, {"text": "FLOOR", "bbox": [300, 41, 330, 51]}]
    assert [(d["level"], d["y"]) for d in level_datums(lines)] == [(2, 81)]


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
def test_native_north_arrow_and_facade_order_rotate_together(turns):
    def rotate(p):
        x, y = p[0] - 100, p[1] - 100
        for _ in range(turns):
            x, y = -y, x
        return x + 100, y + 100
    segs = [((100, 120), (100, 70)), ((100, 70), (95, 80)), ((100, 70), (105, 80))]
    lines = np.array([(*rotate(a), *rotate(b), .5) for a, b in segs])
    x, y = rotate((100, 55))
    arrows = north_arrows([{"text": "N", "bbox": [x - 5, y - 5, x + 5, y + 5]}], {"segments": lines})
    assert len(arrows) == 1
    side = ["top", "right", "bottom", "left"][turns]
    axis = "x" if turns % 2 == 0 else "y"
    assert wall_face(side, arrows[0]["north"]) == "north"
    assert pattern_direction(axis, "north", arrows[0]["north"]) == [-1, -1, 1, 1][turns]


def test_north_requires_arrow_geometry_and_conflicting_directions_stay_unknown():
    assert not north_arrows([{"text": "N", "bbox": [95, 50, 105, 60]}], {"segments": np.array([[100, 70, 100, 120, .5]])})
    assert view_north({"north_arrows": [{"north": [0, -1]}, {"north": [1, 0]}]}, None) is None
    assert caption_face("NORTH EAST ELEVATION") == "northeast"
    assert caption_face("NORTH AND SOUTH ELEVATION") is None
    assert caption_face("NORTH FLOOR PLAN") is None


def test_grid_order_and_perpendicular_elevation_names_can_orient_plan_without_arrow():
    votes = [{"method": "grid_row_fit", "shared_labels": 3, "plan_axis": "x", "side": "bottom", "face": "south", "source_page": 3, "title": "SOUTH ELEVATION"},
             {"method": "grid_row_fit", "shared_labels": 4, "plan_axis": "y", "side": "left", "face": "west", "source_page": 4, "title": "WEST ELEVATION"}]
    north = north_from_grid_faces(votes)
    assert north["north"] == [0, -1] and len(north["source_views"]) == 2
    assert north_from_grid_faces(votes[:1]) is None
    votes[1]["face"] = "east"
    assert north_from_grid_faces(votes) is None
    votes[1]["face"], votes[1]["method"] = "west", "canopy_pattern"
    assert north_from_grid_faces(votes) is None


def test_named_face_resolves_opposite_mirrored_plan_walls():
    plan_page = {"page_number": 1}
    elevation_page = {"page_number": 2}
    plan_title = {"title": "FIRST FLOOR PLAN"}
    elev_title = {"title": "SOUTH ELEVATION"}
    annotated = []
    intervals = [(10, 30), (50, 80), (110, 125)]
    for side, y in (("south", 200), ("north", 10)):
        for i, (a, b) in enumerate(intervals):
            if side == "north":
                a, b = 200 - b, 200 - a
            n = feature(f"{side}{i}", 1)
            n["properties"]["bbox_pdf"] = [a, y, b, y + 5]
            annotated.append((plan_page, n, {}, plan_title, "plan"))
    for x in (0, 200):
        n = feature(f"perpendicular{x}", 1)
        n["properties"]["bbox_pdf"] = [x, 50, x + 5, 100]
        annotated.append((plan_page, n, {}, plan_title, "plan"))
    elevations = []
    for i, (a, b) in enumerate(intervals):
        n = feature(f"e{i}", 2, "elevation")
        n["properties"]["bbox_pdf"] = [a + 400, 300, b + 400, 305]
        annotated.append((elevation_page, n, {}, elev_title, "elevation"))
        elevations.append(n)
    evidence = {"1": {"marks": {}, "view_scales": {"FIRST FLOOR PLAN": {"paper_in_per_ft": .125}}},
                "2": {"view_scales": {"SOUTH ELEVATION": {"paper_in_per_ft": .125}}}}
    assert _pattern_registrations(annotated, evidence) == 0
    evidence["1"]["marks"]["north_arrows"] = [{"north": [0, -1], "bbox": [0, 0, 5, 5], "view": "FIRST FLOOR PLAN"}]
    assert _pattern_registrations(annotated, evidence) == 3
    for i, n in enumerate(elevations):
        reg = n["properties"]["diagnostics"]["grid_registration"][0]
        assert reg["target_feature_id"] == f"south{i}"


def projection_document(values=(48, 48), own=None):
    plans = [feature(f"p{i}", 1, projection=value) for i, value in enumerate(values)]
    for i, n in enumerate(plans):
        n["properties"]["bbox_pdf"] = [i * 100, 0, i * 100 + 50, 10]
    return _pages({1: ("plan", plans), 2: ("elevation", [feature("e", 2, "elevation", projection=own)])})


def test_repeated_plan_projection_fills_missing_depth_with_sources_and_survives_replay():
    result = compose_document(projection_document())
    e = next(s for s in result["canopy_systems"] if s["views"][0]["feature_id"] == "e")
    item = e["typical_dimensions"]["projection"]
    assert item["inches"] == 48 and item["assumption"]
    assert len(item["source_views"]) == 2 and "projection" not in e["dimensions"]
    replay = compose_document(result["pages"])
    again = next(s for s in replay["canopy_systems"] if s["views"][0]["feature_id"] == "e")
    assert again["typical_dimensions"]["projection"] == item
    assert "projection" not in again["dimensions"]
    result["pages"][0]["features"][0]["properties"]["dimensions"]["projection"]["inches"] = 60
    changed = compose_document(result["pages"])
    assert changed["projection_assumption"] is None
    e = changed["pages"][1]["features"][0]["properties"]
    assert "projection" not in e.get("dimensions", {})
    assert "repeated_plan_projection_inferred" not in e["diagnostics"]["review_reasons"]


@pytest.mark.parametrize("values", [(48,), (48, 60)])
def test_single_or_conflicting_plan_projections_do_not_propagate(values):
    assert compose_document(projection_document(values))["projection_assumption"] is None


def test_projection_assumption_never_overwrites_own_measurement_or_uses_estimates():
    result = compose_document(projection_document(own=60))
    e = next(s for s in result["canopy_systems"] if s["views"][0]["feature_id"] == "e")
    assert e["dimensions"]["projection"]["inches"] == 60 and not e["typical_dimensions"]
    pages = projection_document()
    for f in pages[0]["features"]:
        f["properties"]["dimensions"]["projection"]["source"] = "box_edge"
    assert compose_document(pages)["projection_assumption"] is None


def test_repeated_view_of_one_plan_canopy_is_not_two_projection_sources():
    p = feature("p", 1, identity="CAN1", projection=48)
    q = deepcopy(p)
    q["id"] = "q"
    result = compose_document(_pages({1: ("plan", [p]), 2: ("plan", [q]), 3: ("elevation", [feature("e", 3, "elevation")])}))
    assert result["projection_assumption"] is None


def test_linked_plan_proposals_supply_repeated_projection_after_identity_resolution():
    pages = projection_document()
    for i, p in enumerate(pages[0]["features"]):
        p["properties"]["class"] = "projection_candidate"
        p["properties"]["diagnostics"]["canopy_identifiers"] = [f"CAN{i}"]
        e = feature(f"confirmed{i}", 2, "elevation", identity=f"CAN{i}")
        pages[1]["features"].append(e)
    result = compose_document(pages)
    assert result["projection_assumption"]["inches"] == 48


def test_referenced_section_outranks_plan_assumption_but_unreferenced_typical_does_not():
    from test_section_details import _section
    pages = projection_document()
    section = _section("s", 3, "1", projection=60)
    pages += _pages({3: ("elevation", [section])})
    result = compose_document(pages)
    e = next(s for s in result["canopy_systems"] if s["views"][0]["feature_id"] == "e")
    assert e["typical_dimensions"]["projection"]["inches"] == 48
    pages[1]["features"][0]["properties"]["diagnostics"]["callout_references"] = [{"sheet_code": "A3", "detail_number": "1"}]
    result = compose_document(pages)
    e = next(s for s in result["canopy_systems"] if s["views"][0]["feature_id"] == "e")
    assert e["typical_dimensions"]["projection"]["inches"] == 60
    assert e["typical_dimensions"]["projection"]["source"] == "typical_section"


@pytest.mark.parametrize("shuffle", [False, True])
def test_real_stacked_floor_regression_has_no_wrong_links(shuffle):
    fixture = json.loads((Path(__file__).parent / "fixtures/link_floor_identity_20261006.json").read_text(encoding="utf-8"))
    pages = fixture["pages"]
    if shuffle:
        rng = random.Random(260106)
        rng.shuffle(pages)
        for page in pages:
            rng.shuffle(page["features"])
    for page in pages:
        enrich_page_features(page)
    apply_drawing_evidence(pages, fixture["evidence"])
    result = compose_document(pages)
    proposed = {}
    for page in result["pages"]:
        for f in page["features"]:
            for fid in f["properties"]["diagnostics"]["member_ids"]:
                proposed[fid] = f["properties"].get("canopy_system_id") or fid
    assert set(proposed) == set(fixture["truth"])
    tp = 0
    for a, b in itertools.combinations(proposed, 2):
        if proposed[a] == proposed[b]:
            assert fixture["truth"][a] == fixture["truth"][b], (a, b)
            tp += 1
    assert tp >= 6
