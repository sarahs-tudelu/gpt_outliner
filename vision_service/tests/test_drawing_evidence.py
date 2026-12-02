import fitz
import pytest

from app.pipeline.dimensions import (bind_dimensions, classify_dimension_text, extract_dimensions,
                                     format_feet_inches, parse_length_inches, snap_scale, view_scales)
from app.pipeline.document_composer import compose_document
from app.pipeline.drawing_evidence import apply_drawing_evidence, extract_page_evidence, section_cut_targets
from app.pipeline.drawing_marks import assign_view, extract_drawing_marks, parse_scale
from app.pipeline.grid_registration import (assign_one_to_one, fit_row, plan_frame, register_elevation,
                                            register_plan, registration_score)

FT = 9.0  # 1/8" = 1'-0": 9 PDF points per real foot


def _bubble(page, center, label, *, leader=(0, 1), jog=None):
    x, y = center
    page.draw_circle(center, 9, color=(0, 0, 0), width=0.5)
    page.insert_text((x - 3, y + 3), label, fontsize=7)
    start = (x + 9 * leader[0], y + 9 * leader[1])
    if jog is None:
        page.draw_line(start, (start[0] + 60 * leader[0], start[1] + 60 * leader[1]), width=0.3)
        return
    knee = (start[0], start[1] + 8)
    page.draw_line(start, knee, width=0.3)
    page.draw_line(knee, (knee[0] + jog, knee[1] + 8), width=0.3)
    page.draw_line((knee[0] + jog, knee[1] + 8), (knee[0] + jog, knee[1] + 60), width=0.3)


def _callout(page, center, detail, sheet, cut_to):
    x, y = center
    page.draw_circle(center, 12, color=(0, 0, 0), width=0.5)
    page.draw_line((x - 12, y), (x + 12, y), width=0.5)
    page.insert_text((x - 3, y - 3), detail, fontsize=7)
    page.insert_text((x - 9, y + 9), sheet, fontsize=6)
    page.draw_line((x, y - 12), cut_to, width=0.5)


def _dimension(page, x0, x1, y, text):
    """Architectural dimension: line, 45-degree ticks, extension lines, text above."""
    page.draw_line((x0 - 4, y), (x1 + 4, y), width=0.3)
    for x in (x0, x1):
        page.draw_line((x - 2, y + 2), (x + 2, y - 2), width=1.2)
        page.draw_line((x, y - 6), (x, y + 3), width=0.3)
    page.insert_text(((x0 + x1) / 2 - 12, y - 2), text, fontsize=6)


def _title(page, x, y, number, title, scale="SCALE: 1/8\" = 1'-0\""):
    page.insert_text((x - 20, y), number, fontsize=14)
    page.insert_text((x, y), title, fontsize=14)
    page.insert_text((x, y + 14), scale, fontsize=6)


def _plan_page(document):
    page = document.new_page(width=900, height=700)
    for index, label in enumerate(("1", "2", "3")):
        _bubble(page, (200 + index * 20 * FT, 60), label)
    for index, label in enumerate(("A", "B")):
        _bubble(page, (60, 200 + index * 20 * FT), label, leader=(1, 0))
    # A 19'-0" x 4'-0" canopy outline on the bottom face between grids 1 and 3.
    page.draw_rect(fitz.Rect(210, 400, 210 + 19 * FT, 400 + 4 * FT), width=0.3, dashes="[4 2] 0")
    _dimension(page, 210, 210 + 19 * FT, 460, "19'-0\"")
    _callout(page, (300, 520), "3", "A310", (300, 380))
    _title(page, 150, 640, "1", "ROOF PLAN")
    for other in range(4):
        page.insert_text((700, 100 + 10 * other), "NOTE", fontsize=6)
    return page


def _elevation_page(document, mirrored=False):
    page = document.new_page(width=900, height=700)
    labels = ("3", "2", "1") if mirrored else ("1", "2", "3")
    for index, label in enumerate(labels):
        _bubble(page, (200 + index * 20 * FT, 80), label)
    page.draw_rect(fitz.Rect(210, 300, 210 + 19 * FT, 306), width=0.3)
    _title(page, 150, 640, "2", "SOUTH ELEVATION")
    for other in range(4):
        page.insert_text((700, 100 + 10 * other), "NOTE", fontsize=6)
    return page


def test_parse_lengths_and_kinds():
    assert parse_length_inches("19'-0\"")[0] == 228
    assert parse_length_inches("18'-7 1/2\"")[0] == 223.5
    assert parse_length_inches("2' - 8\" CL TO F.O.")[0] == 32
    assert parse_length_inches("6\"")[0] == 6
    assert parse_length_inches("18’-0”")[0] == 216
    assert classify_dimension_text("T.O. PARAPET 1 = 18' - 0\"")["kind"] == "level"
    labelled = classify_dimension_text("4'-0\" CANOPY DEPTH")
    assert labelled["kind"] == "span" and labelled["role_hint"] == "projection" and labelled["mentions_canopy"]
    assert classify_dimension_text("RAIL, EXTEND 30\" MIN. BEYOND EDGE OF")["kind"] == "note"
    assert classify_dimension_text("NO LENGTH HERE") is None
    assert format_feet_inches(223.5) == "18'-7 1/2\""


def test_scales_parse_and_snap():
    assert parse_scale("SCALE: 3/32\" = 1'-0\"")["paper_in_per_ft"] == pytest.approx(3 / 32)
    assert parse_scale("SCALE: 1 1/2\" = 1'-0\"")["paper_in_per_ft"] == pytest.approx(1.5)
    assert parse_scale("1\" = 20'")["paper_in_per_ft"] == pytest.approx(1 / 20)
    assert parse_scale("SCALE: NTS")["nts"] is True
    assert snap_scale(0.1242) == 0.125
    assert snap_scale(0.14) is None


def test_marks_read_grid_rows_callouts_and_titles():
    document = fitz.open()
    page = _plan_page(document)
    marks = extract_drawing_marks(page)
    rows = {row["axis"]: row for row in marks["grid_lines"]}
    assert [line["label"] for line in rows["x"]["lines"]] == ["1", "2", "3"]
    assert [line["position"] for line in rows["x"]["lines"]] == pytest.approx([200, 380, 560], abs=0.5)
    assert [line["label"] for line in rows["y"]["lines"]] == ["A", "B"]
    callout = marks["callouts"][0]
    assert (callout["detail"], callout["sheet_code"]) == ("3", "A310")
    assert callout["cut_line"][1][1] == pytest.approx(380, abs=1)
    title = marks["view_titles"][0]
    assert (title["number"], title["title"], title["scale"]["paper_in_per_ft"]) == ("1", "ROOF PLAN", 0.125)
    assert assign_view([210, 400, 381, 436], marks)["number"] == "1"


def test_jogged_bubble_reports_the_grid_line_not_the_bubble():
    document = fitz.open()
    page = document.new_page(width=600, height=400)
    _bubble(page, (100, 60), "1")
    _bubble(page, (130, 60), "1.5", jog=-12)
    _bubble(page, (160, 60), "2")
    row = extract_drawing_marks(page)["grid_lines"][0]
    positions = {line["label"]: line["position"] for line in row["lines"]}
    assert positions["1.5"] == pytest.approx(118, abs=0.5)
    assert next(line for line in row["lines"] if line["label"] == "1.5")["jogged"]


def test_dimension_span_scale_and_binding():
    document = fitz.open()
    page = _plan_page(document)
    marks = extract_drawing_marks(page)
    dimensions = extract_dimensions(page, marks=marks)
    record = next(d for d in dimensions if d["text"] == "19'-0\"")
    assert record["span_pt"] == pytest.approx(19 * FT, abs=0.5)
    assert record["standard_scale"] == 0.125
    assert record["view"] == "ROOF PLAN"
    assert view_scales(dimensions, marks)["ROOF PLAN"]["paper_in_per_ft"] == 0.125
    bound = bind_dimensions([210, 400, 210 + 19 * FT, 436], "plan", dimensions, view="ROOF PLAN")
    assert bound["values"]["width"]["inches"] == 228
    # A second, equally aligned canopy nearer the string makes the binding ambiguous.
    rival = [210, 440, 210 + 19 * FT, 452]
    assert bind_dimensions([210, 400, 210 + 19 * FT, 436], "plan", dimensions, others=[rival])["values"] == {}


def test_mask_rectangles_are_not_extension_lines():
    document = fitz.open()
    page = document.new_page(width=400, height=300)
    page.draw_line((50, 150), (50 + 10 * FT, 150), width=0.3)
    # A white text mask crossing the dimension line must not end the span.
    page.draw_rect(fitz.Rect(80, 140, 110, 160), color=None, fill=(1, 1, 1))
    for x in (50, 50 + 10 * FT):
        page.draw_line((x - 2, 152), (x + 2, 148), width=1.2)
    page.insert_text((85, 148), "10'-0\"", fontsize=6)
    record = next(d for d in extract_dimensions(page) if d["text"] == "10'-0\"")
    assert record["span_pt"] == pytest.approx(10 * FT, abs=0.5)


def test_grid_fit_registration_sides_and_assignment():
    plan = plan_frame({"grid_lines": [
        {"axis": "x", "lines": [{"label": "1", "position": 100}, {"label": "2", "position": 200}, {"label": "3", "position": 300}], "offset": 50},
        {"axis": "y", "lines": [{"label": "A", "position": 100}, {"label": "B", "position": 400}], "offset": 40}]})
    # Same face at twice the scale, plus one mislocated bubble the consensus rejects.
    south = {"axis": "x", "offset": 20, "lines": [{"label": "1", "position": 50}, {"label": "2", "position": 250},
                                                  {"label": "3", "position": 450}, {"label": "4", "position": 700}]}
    fit = fit_row(south, plan)
    assert fit["plan_axis"] == "x" and fit["slope"] == pytest.approx(0.5)
    north = {"axis": "x", "offset": 20, "lines": [{"label": "3", "position": 50}, {"label": "2", "position": 250},
                                                  {"label": "1", "position": 450}]}
    south_reg = register_elevation([60, 40, 440, 50], [south], plan)
    north_reg = register_elevation([60, 40, 440, 50], [north], plan)
    assert south_reg["side"] == "bottom" and north_reg["side"] == "top"
    assert south_reg["interval"] == pytest.approx([105, 295], abs=0.5)
    bottom = register_plan([105, 380, 295, 400], plan)
    assert [r["side"] for r in bottom] == ["bottom"]
    assert registration_score(south_reg, bottom[0]) > 0.95
    assert registration_score(north_reg, bottom[0]) == 0.0
    chosen = assign_one_to_one([(0.9, "e1", "p1"), (0.8, "e2", "p1"), (0.6, "e2", "p2")], 0.5)
    assert [(left, right) for _, left, right in chosen] == [("e1", "p1"), ("e2", "p2")]


def _feature(fid, cls, bbox, family):
    unresolved = cls == "projection_candidate"
    return {"type": "Feature", "id": fid, "properties": {
        "class": cls, "bbox_pdf": bbox, "needs_review": unresolved,
        "diagnostics": {"view_family": family, "review_reasons": ["identity_unresolved"] if unresolved else []}}}


def _evidence_document():
    document = fitz.open()
    _plan_page(document)
    _elevation_page(document)
    evidence = {"version": "test", "pages": {str(i + 1): extract_page_evidence(document[i]) for i in range(2)}}
    pages = [
        {"page_number": 1, "sheet_code": "A101", "view_family": "plan",
         "features": [_feature("plan-1", "projection_candidate", [210, 400, 210 + 19 * FT, 436], "plan")]},
        {"page_number": 2, "sheet_code": "A201", "view_family": "elevation",
         "features": [_feature("elev-1", "canopy", [210, 300, 210 + 19 * FT, 306], "elevation")]},
    ]
    return pages, evidence


def test_evidence_joins_plan_and_elevation_by_grid_bay_and_reports_dimensions():
    pages, evidence = _evidence_document()
    summary = apply_drawing_evidence(pages, evidence)
    assert summary["plan_frames"] == 1 and summary["registered_features"] == 2
    plan_feature = pages[0]["features"][0]["properties"]
    assert plan_feature["dimensions"]["width"]["inches"] == 228
    assert plan_feature["diagnostics"]["drawing_view"]["number"] == "1"
    result = compose_document(pages)
    [system] = [s for s in result["canopy_systems"] if len(s["views"]) > 1]
    assert system["match_methods"] == ["cross_view_grid"]
    assert system["dimensions"]["width"]["inches"] == 228
    assert not system["needs_review"]
    assert result["summary"]["plan_canopies"] == 1


def test_written_dimension_conflict_vetoes_grid_join():
    pages, evidence = _evidence_document()
    apply_drawing_evidence(pages, evidence)
    pages[1]["features"][0]["properties"]["dimensions"] = {"width": {"inches": 300, "source": "dimension_string"}}
    result = compose_document(pages)
    assert all(len(s["views"]) == 1 for s in result["canopy_systems"])


def test_section_cut_reaches_canopy_and_marker_needs_same_view():
    marks = {"callouts": [
        {"detail": "3", "sheet_code": "A310", "center": [300, 520], "view": "ROOF PLAN",
         "cut_ray": {"start": [300, 508], "direction": [0, -1], "coverage": [[0, 128]]}},
        {"detail": "5", "sheet_code": "A310", "center": [600, 520], "view": "OTHER",
         "cut_ray": {"start": [600, 508], "direction": [0, -1], "coverage": [[0, 10]]}}]}
    boxes = {"a": [210, 400, 381, 436], "b": [560, 300, 640, 320]}
    found = section_cut_targets(marks, boxes, {"a": "ROOF PLAN", "b": "ROOF PLAN"})
    assert found["a"][0]["method"] == "section_cut" and found["a"][0]["detail_number"] == "3"
    assert "b" not in found  # stub does not reach it and the marker is in another view


def test_pages_without_evidence_are_left_unchanged():
    pages, _ = _evidence_document()
    summary = apply_drawing_evidence(pages, {"pages": {}})
    assert summary["features"] == 0
    assert "dimensions" not in pages[0]["features"][0]["properties"]
