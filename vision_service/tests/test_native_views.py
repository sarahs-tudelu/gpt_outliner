from __future__ import annotations

import sys
from pathlib import Path

import fitz
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.pipeline.native_views import split_native_views, title_family  # noqa: E402


@pytest.mark.parametrize("text, family", [
    ("ROOF PLAN", "plan"),
    ("ENLARGED FLOOR PLAN", "plan"),
    ("BUILDING SECTION KEYPLAN", "plan"),
    ("OUTSIDE MEAL DELIVERY CANOPY REFLECTED CEILING PLAN", "plan"),
    ("PLAN DETAIL AT COLUMN", "plan"),
    ("NORTH ELEVATION", "elevation"),
    ("WALL SECTION @ LOADING ENTRANCE", "elevation"),
    ("TYPICAL JOIST BEARING ROOF FRAMING SECTION", "elevation"),
    ("SECTION DETAIL", "elevation"),
    ("ELEVATION @ MEDIA WALL END", "elevation"),
    ("DETAIL AT REVEALS", "ambiguous"),
    ("TYP. DETAIL - CANOPY TIE ROD CONNECTION", "ambiguous"),
    ("AV CABINET", "ambiguous"),
    ("FINISH SCHEDULE", "other"),
    ("TYPICAL SECTION NOTES", "other"),
])
def test_title_family_uses_the_head_noun(text: str, family: str) -> None:
    assert title_family(text)[0] == family


def _sheet(views: list[tuple[str, fitz.Rect]], *, notes: bool = True) -> fitz.Document:
    """A 24x16 in sheet: frame, right title strip with sheet number, titled views."""
    document = fitz.open()
    page = document.new_page(width=1728, height=1152)
    page.draw_rect(fitz.Rect(36, 36, 1692, 1116), width=1.5)
    page.draw_line((1500, 36), (1500, 1116), width=1.2)
    page.insert_text((1520, 200), "ARCHITECT OF RECORD", fontsize=8)
    page.insert_text((1540, 1080), "A-101", fontsize=30)
    for index, (title, box) in enumerate(views):
        page.draw_rect(box, width=1)
        for step in range(1, 6):
            x = box.x0 + step * box.width / 6
            page.draw_line((x, box.y0), (x, box.y1), width=.5)
        page.draw_line((box.x0, box.y0 + box.height / 2), (box.x1, box.y0 + box.height / 2), width=.5)
        if notes:
            page.insert_text((box.x1 + 8, box.y0 + 20), f"NOTE {index + 1} TEXT", fontsize=8)
            page.insert_text((box.x0 + 10, box.y0 + 14), "TYP.", fontsize=8)
        if title:
            page.insert_text((box.x0, box.y1 + 40), title, fontsize=18)
            page.insert_text((box.x0, box.y1 + 58), "SCALE: 1/8\" = 1'-0\"", fontsize=9)
    return document


def _stored_rotated(landscape: fitz.Document, rotation: int) -> fitz.Document:
    """Store the same displayed sheet as a portrait page with /Rotate, as CAD exports do."""
    stored = fitz.open()
    page = stored.new_page(width=landscape[0].rect.height, height=landscape[0].rect.width)
    page.show_pdf_page(page.rect, landscape, 0, rotate=90 if rotation == 90 else -90)
    page.set_rotation(rotation)
    return stored


def _contains(region: dict, box: fitz.Rect) -> bool:
    return fitz.Rect(region["bbox_pdf"]).contains(box)


def test_two_titled_views_split_confidently_without_the_title_block() -> None:
    plan, elevation = fitz.Rect(100, 120, 620, 520), fitz.Rect(800, 200, 1300, 460)
    page = _sheet([("ROOF PLAN", plan), ("NORTH ELEVATION", elevation)])[0]
    result = split_native_views(page)
    assert result["decision"] == "confident", result["reasons"]
    families = {region["title"]: region for region in result["regions"]}
    assert set(families) == {"ROOF PLAN", "NORTH ELEVATION"}
    assert families["ROOF PLAN"]["family"] == "plan" and _contains(families["ROOF PLAN"], plan)
    assert families["NORTH ELEVATION"]["family"] == "elevation" and _contains(families["NORTH ELEVATION"], elevation)
    assert all(region["source"] == "native_layout" and region["bbox_pdf"][2] <= 1500 for region in result["regions"])
    assert not fitz.Rect(families["ROOF PLAN"]["bbox_pdf"]).intersects(fitz.Rect(families["NORTH ELEVATION"]["bbox_pdf"]))
    assert families["ROOF PLAN"]["scale_text"].startswith("SCALE")


def test_detail_only_caption_falls_back() -> None:
    page = _sheet([("ROOF PLAN", fitz.Rect(100, 120, 620, 520)), ("DETAIL AT CANOPY", fitz.Rect(800, 200, 1300, 460))])[0]
    result = split_native_views(page)
    assert result["decision"] == "fallback"
    assert "ambiguous_family" in result["reasons"]


def test_untitled_drawing_falls_back() -> None:
    page = _sheet([("ROOF PLAN", fitz.Rect(100, 120, 620, 520)), ("", fitz.Rect(800, 150, 1300, 420))])[0]
    result = split_native_views(page)
    assert result["decision"] == "fallback"
    assert "unassigned_ink" in result["reasons"]


@pytest.mark.parametrize("rotation", [90, 270])
def test_rotated_sheet_reports_boxes_in_the_displayed_frame(rotation: int) -> None:
    plan = fitz.Rect(100, 120, 620, 520)
    page = _stored_rotated(_sheet([("ROOF PLAN", plan)]), rotation)[0]
    assert page.rotation == rotation and page.rect == fitz.Rect(0, 0, 1728, 1152)
    result = split_native_views(page)
    assert result["decision"] == "confident", result["reasons"]
    assert result["regions"][0]["family"] == "plan"
    assert _contains(result["regions"][0], plan)
    assert page.rect.contains(fitz.Rect(result["regions"][0]["bbox_pdf"]))


def test_textless_page_falls_back() -> None:
    document = fitz.open()
    page = document.new_page(width=1728, height=1152)
    page.draw_rect(fitz.Rect(100, 100, 600, 500))
    result = split_native_views(page)
    assert result["decision"] == "fallback" and result["reasons"] == ["no_native_text"]
    assert result["regions"] == []
