import fitz

from app.pipeline.document_composer import compose_document
from app.pipeline.drawing_evidence import apply_drawing_evidence, extract_page_evidence
from app.pipeline.levels import canopy_level_from_datums, canopy_relation, level_ordinal, plan_level
from test_drawing_evidence import FT, _bubble, _title


def test_level_names():
    assert level_ordinal("SECOND FLOOR PLAN") == 2
    assert level_ordinal("LEVEL 3 FLOOR PLAN") == 3
    assert level_ordinal("1ST FLOOR REFLECTED CEILING PLAN") == 1
    assert level_ordinal("ROOF PLAN") == 99
    assert level_ordinal("BASEMENT PLAN") == -1
    assert level_ordinal("ENLARGED ENTRY PLAN") is None
    assert plan_level(["FIRST FLOOR PLAN", "SECOND FLOOR PLAN"]) is None
    assert canopy_relation("LINE OF CANOPY ABOVE") == "above"
    assert canopy_relation("PRE-MANUFACTURED CANOPY BELOW, TYP") == "below"
    assert canopy_relation("LINE OF ROOF ABOVE") is None
    datums = [{"level": 1, "y": 500}, {"level": 2, "y": 380}, {"level": 99, "y": 200}]
    assert canopy_level_from_datums([100, 330, 200, 340], datums) == 2
    assert canopy_level_from_datums([100, 450, 200, 470], datums) == 1


def _node(fid, page, family, cls, *, floor=None, stack=None, grid=None, view=None):
    diagnostics = {"view_family": "plan" if family == "plan" else "elevation", "drawing_family": family,
                   "review_reasons": ["identity_unresolved"] if cls == "projection_candidate" else [],
                   "grid_registration": grid or [], **({"drawing_level": floor} if floor else {}),
                   **({"plan_stack": {"id": stack}} if stack else {}),
                   **({"drawing_view": {"title": view}} if view else {})}
    return {"type": "Feature", "id": fid, "properties": {"class": cls, "bbox_pdf": [0, 0, 10, 10],
                                                          "needs_review": cls == "projection_candidate", "diagnostics": diagnostics}}


def _reg(plan_page, lo=100, hi=300):
    return {"plan_page": plan_page, "plan_axis": "x", "side": "bottom", "interval": [lo, hi], "bay": ["1", "3"], "shared_labels": 3}


def _pages(features_by_page):
    return [{"page_number": n, "sheet_code": f"A{n}", "view_family": family, "features": features}
            for n, (family, features) in features_by_page.items()]


def _systems(result):
    return [sorted((v["page_number"], v["feature_id"]) for v in s["views"]) for s in result["canopy_systems"]]


def test_one_canopy_repeated_on_upper_floor_and_roof_plans_is_one_canopy():
    plan = lambda fid, n, floor: _node(fid, n, "plan", "projection_candidate", floor=floor, stack="s1", grid=[_reg(n)])
    pages = _pages({
        1: ("plan", [plan("p1", 1, {"plan_level": 1, "level": 1, "relation": "at", "explicit": False})]),
        2: ("plan", [plan("p2", 2, {"plan_level": 2, "level": None, "relation": "below", "explicit": True})]),
        3: ("plan", [plan("roof", 3, {"plan_level": 99, "level": None, "relation": "below", "explicit": True})]),
        4: ("elevation", [_node("e1", 4, "elevation", "canopy", grid=[_reg(1), _reg(2), _reg(3)],
                                floor={"level": 1, "relation": "at", "explicit": True}, view="SOUTH ELEVATION")]),
    })
    result = compose_document(pages)
    assert _systems(result) == [[(1, "p1"), (2, "p2"), (3, "roof"), (4, "e1")]]


def test_stacked_canopies_on_two_floors_stay_separate_and_pair_by_floor():
    plan = lambda fid, n, level: _node(fid, n, "plan", "projection_candidate", stack="s1", grid=[_reg(n)],
                                       floor={"plan_level": level, "level": level, "relation": "above", "explicit": True})
    elevation = lambda fid, level: _node(fid, 3, "elevation", "canopy", grid=[_reg(1), _reg(2)], view="SOUTH ELEVATION",
                                         floor={"level": level, "relation": "at", "explicit": True})
    pages = _pages({1: ("plan", [plan("p1", 1, 1)]), 2: ("plan", [plan("p2", 2, 2)]),
                    3: ("elevation", [elevation("e2", 2), elevation("e1", 1)])})
    result = compose_document(pages)
    assert sorted(_systems(result)) == [[(1, "p1"), (3, "e1")], [(2, "p2"), (3, "e2")]]


def test_assumed_floors_pair_by_affinity_when_the_elevation_shows_two_canopies():
    plan = lambda fid, n: _node(fid, n, "plan", "projection_candidate", stack="s1", grid=[_reg(n)],
                                floor={"plan_level": n, "level": n, "relation": "at", "explicit": False})
    elevation = lambda fid, level: _node(fid, 3, "elevation", "canopy", grid=[_reg(1), _reg(2)], view="SOUTH ELEVATION",
                                         floor={"level": level, "relation": "at", "explicit": True})
    result = compose_document(_pages({1: ("plan", [plan("p1", 1)]), 2: ("plan", [plan("p2", 2)]),
                                      3: ("elevation", [elevation("e1", 1), elevation("e2", 2)])}))
    assert sorted(_systems(result)) == [[(1, "p1"), (3, "e1")], [(2, "p2"), (3, "e2")]]


def test_stated_floor_mismatch_blocks_the_grid_join():
    outline = _node("p2", 2, "plan", "projection_candidate", grid=[_reg(2)],
                    floor={"plan_level": 2, "level": 2, "relation": "above", "explicit": True})
    view = _node("e1", 3, "elevation", "canopy", grid=[_reg(2)], floor={"level": 1, "relation": "at", "explicit": True})
    result = compose_document(_pages({2: ("plan", [outline]), 3: ("elevation", [view])}))
    assert all(len(system["views"]) == 1 for system in result["canopy_systems"])


def test_plan_only_repeats_are_grouped_but_never_counted():
    plan = lambda fid, n: _node(fid, n, "plan", "projection_candidate", stack="s1", grid=[_reg(n)],
                                floor={"plan_level": n, "level": n, "relation": "at", "explicit": False})
    result = compose_document(_pages({1: ("plan", [plan("p1", 1)]), 2: ("plan", [plan("p2", 2)])}))
    assert result["canopy_systems"] == [] and result["summary"]["plan_canopies"] == 0


def _level_plan(document, title, note=None):
    page = document.new_page(width=900, height=700)
    for index, label in enumerate(("1", "2", "3")):
        _bubble(page, (200 + index * 20 * FT, 60), label)
    for index, label in enumerate(("A", "B")):
        _bubble(page, (60, 200 + index * 20 * FT), label, leader=(1, 0))
    page.draw_rect(fitz.Rect(210, 400, 210 + 19 * FT, 436), width=0.3)
    if note:
        page.insert_text((215, 452), note, fontsize=6)
    _title(page, 150, 640, "1", title)
    for row in range(4):
        page.insert_text((700, 100 + 10 * row), "NOTE", fontsize=6)


def test_evidence_reads_plan_floors_notes_and_stacks_repeats():
    document = fitz.open()
    _level_plan(document, "FIRST FLOOR PLAN")
    _level_plan(document, "SECOND FLOOR PLAN", "CANOPY BELOW")
    evidence = {"pages": {str(i + 1): extract_page_evidence(document[i]) for i in range(2)}}
    outline = lambda n: {"type": "Feature", "id": f"p{n}", "properties": {
        "class": "projection_candidate", "bbox_pdf": [210, 400, 210 + 19 * FT, 436], "needs_review": True,
        "diagnostics": {"view_family": "plan", "review_reasons": ["identity_unresolved"]}}}
    pages = [{"page_number": n, "sheet_code": f"A10{n}", "view_family": "plan", "features": [outline(n)]} for n in (1, 2)]
    summary = apply_drawing_evidence(pages, evidence)
    first, second = (p["features"][0]["properties"]["diagnostics"] for p in pages)
    assert summary["plan_stacks"] == 1 and first["plan_stack"]["id"] == second["plan_stack"]["id"]
    assert first["drawing_level"] == {"plan_level": 1, "level": 1, "relation": "at", "explicit": False}
    assert second["drawing_level"]["relation"] == "below" and second["drawing_level"]["plan_level"] == 2
