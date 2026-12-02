from app.pipeline.document_composer import compose_document
from test_plan_levels import _node, _pages


def _section(fid, page, number, projection=None, fascia=None):
    node = _node(fid, page, "section", "canopy", view=f"{number} WALL SECTION")
    diag = node["properties"]["diagnostics"]
    diag["detail_numbers"] = [str(number)]
    dims = {}
    if projection:
        dims["projection"] = {"inches": projection, "source": "dimension_string", "text": f"{projection // 12}'-0\" CANOPY DEPTH"}
    if fascia:
        dims["fascia"] = {"inches": fascia, "source": "dimension_label"}
    node["properties"]["dimensions"] = dims
    return node


def _canopy(fid, page, cut=None, family="elevation", width=None):
    node = _node(fid, page, family, "canopy" if family != "plan" else "projection_candidate", view="SOUTH ELEVATION" if family != "plan" else None)
    if cut:
        node["properties"]["diagnostics"]["callout_references"] = [{"detail_number": cut[0], "sheet_code": cut[1]}]
    if width:
        node["properties"]["dimensions"] = {"width": {"inches": width, "source": "dimension_string"}}
    return node


def _doc(pages):
    built = _pages(pages)
    for page in built:
        page["sheet_code"] = {5: "A310"}.get(page["page_number"], page["sheet_code"])
    return compose_document(built)


def test_typical_section_is_shared_not_merged():
    result = _doc({2: ("elevation", [_canopy("e1", 2, ("3", "A310")), ]),
                   3: ("elevation", [_canopy("e2", 3, ("3", "A310"))]),
                   5: ("elevation", [_section("s-deck", 5, 3, projection=48, fascia=12), _section("s-attach", 5, 3)])})
    systems = result["canopy_systems"]
    assert len(systems) == 2  # two canopies, the section counted in neither
    assert all(s["section_details"] == ["section-detail-001"] for s in systems)
    assert all(s["typical_dimensions"]["projection"]["inches"] == 48 for s in systems)
    assert all(s["typical_dimensions"]["projection"]["source"] == "typical_section" for s in systems)
    [detail] = result["section_details"]
    assert sorted(detail["referenced_by"]) == sorted(s["system_id"] for s in systems)
    assert result["link_confidence"]["views"] == 2  # sections are not missed links


def test_section_cut_resolves_the_plan_outline_it_crosses():
    result = _doc({1: ("plan", [_canopy("p1", 1, ("3", "A310"), family="plan")]),
                   5: ("elevation", [_section("s-deck", 5, 3, projection=48)])})
    [system] = result["canopy_systems"]
    assert system["views"][0]["feature_id"] == "p1" and system["typical_dimensions"]["projection"]["inches"] == 48
    assert result["summary"]["plan_canopies"] == 1


def test_unreferenced_canopy_infers_only_an_agreed_typical_section():
    agreed = _doc({2: ("elevation", [_canopy("e1", 2)]),
                   5: ("elevation", [_section("s1", 5, 3, projection=48), _section("s2", 5, 4, projection=48)])})
    [system] = agreed["canopy_systems"]
    assert system["typical_dimensions"]["projection"]["source"] == "typical_section_inferred"
    assert "typical_section_inferred" in system["views"][0].get("review", []) or system["needs_review"]
    split = _doc({2: ("elevation", [_canopy("e1", 2)]),
                  5: ("elevation", [_section("s1", 5, 3, projection=48), _section("s2", 5, 4, projection=36)])})
    assert split["canopy_systems"][0]["typical_dimensions"] == {}


def test_own_written_dimension_wins_and_conflict_is_flagged():
    own = _canopy("e1", 2, ("3", "A310"))
    own["properties"]["dimensions"] = {"projection": {"inches": 60, "source": "dimension_string"}}
    result = _doc({2: ("elevation", [own]), 5: ("elevation", [_section("s-deck", 5, 3, projection=48)])})
    [system] = result["canopy_systems"]
    assert "projection" not in system["typical_dimensions"] and system["needs_review"]


def test_inferred_typical_projection_is_audited_only_when_an_audit_runs():
    from test_plan_levels import _reg
    outline = _node("p1", 1, "plan", "projection_candidate", grid=[_reg(1)])
    linked = _node("e1", 2, "elevation", "canopy", grid=[_reg(1)], view="SOUTH ELEVATION")
    lonely = _node("e2", 3, "elevation", "canopy", view="NORTH ELEVATION")
    result = _doc({1: ("plan", [outline]), 2: ("elevation", [linked]), 3: ("elevation", [lonely]),
                   5: ("elevation", [_section("s1", 5, 3, projection=48)])})
    confidence = result["link_confidence"]
    assert confidence["audit"] == "targeted"
    whys = {t["system_id"]: t["why"] for t in confidence["audit_targets"]}
    trusted = next(s["system_id"] for s in result["canopy_systems"] if len(s["views"]) == 2)
    assert whys[trusted] == "typical_dimension_inferred"
    assert "confirm projection only" in confidence["audit_instruction"]
