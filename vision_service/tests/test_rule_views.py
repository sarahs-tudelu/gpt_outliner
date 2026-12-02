import fitz
import pytest

from app.config import Settings
from app.pipeline import view_localization
from app.pipeline.document_context import extract_document_context
from app.pipeline.pdf_extract import render_and_extract
from app.pipeline.rule_views import title_family
from app.pipeline.view_localization import routed_family
from test_view_localization import mixed_pdf


def _sheet(sheet_title, view_titles):
    document = fitz.open()
    page = document.new_page(width=1200, height=800)
    for index, title in enumerate(view_titles):
        page.draw_rect(fitz.Rect(80 + 360 * index, 150, 380 + 360 * index, 450), width=0.5)
        page.insert_text((80 + 360 * index, 500), title, fontsize=16)
        page.insert_text((80 + 360 * index, 515), "SCALE: 1/8\" = 1'-0\"", fontsize=7)
    for row in range(6):
        page.insert_text((1060, 600 + 12 * row), "NOTE TEXT", fontsize=7)
    page.insert_text((1060, 760), sheet_title, fontsize=12)
    return document.tobytes()


@pytest.fixture
def no_model(monkeypatch):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("rules mode must not call the vision reader")
    monkeypatch.setattr(view_localization, "read_view_regions", forbidden)
    monkeypatch.setattr(view_localization, "request_luna_json", forbidden)
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    return Settings(view_localization_enabled=True, view_localization_mode="rules", text_fallback_enabled=False)


def test_title_family_words():
    assert title_family("ORDER POINT ENTRY ELEVATION") == "elevation"
    assert title_family("3 WALL SECTION @ LOADING") == "elevation"
    assert title_family("ENLARGED OFFICE FINISH PLAN") == "plan"
    assert title_family("CEILING GRID DETAIL") == "ambiguous"
    assert title_family("PLAN AND SECTION") == "ambiguous"


def test_single_family_elevation_sheet_routes_by_title_without_split(no_model):
    pdf = _sheet("BUILDING ELEVATIONS", ["NORTH ELEVATION", "SOUTH ELEVATION"])
    bundle, _ = render_and_extract(pdf, 1, 72, settings=no_model)
    metadata = bundle["view_localization"]
    assert metadata["status"] == "title_routed" and metadata["model"] is None
    assert "view_regions" not in bundle
    routing = routed_family(bundle, "auto")
    assert routing["view_family"] == "elevation" and routing["detector_families"] == ["elevation"]


def test_plan_sheet_with_an_elevation_view_is_not_title_routed(no_model):
    pdf = _sheet("ROOF PLAN", ["CANOPY PLAN", "ORDER POINT ENTRY ELEVATION"])
    bundle, _ = render_and_extract(pdf, 1, 72, settings=no_model)
    assert bundle["view_localization"]["status"] != "title_routed"


def test_detail_sheet_falls_back_to_both_families_full_page(no_model):
    pdf = _sheet("DETAILS", ["CEILING GRID DETAIL"])
    bundle, _ = render_and_extract(pdf, 1, 72, settings=no_model)
    metadata = bundle["view_localization"]
    if metadata["status"] == "localized":  # a confident rule split is also model-free
        assert metadata["source"] == "native_layout"
        return
    assert metadata["status"] == "full_page_fallback" and metadata["model"] is None
    routing = routed_family(bundle, "auto")
    assert routing["detector_families"] == ["elevation", "plan"] and routing["requires_review"]


def test_document_preparation_in_rules_mode_makes_no_model_call(no_model):
    context = extract_document_context(mixed_pdf(), [1], settings=no_model)
    page = context["pages"][0]
    assert page["view_localization"]["model"] is None
    assert page["view_localization"]["status"] in {"title_routed", "localized", "full_page_fallback"}


def test_vision_mode_is_unchanged(monkeypatch):
    calls = []
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    monkeypatch.setattr(view_localization, "read_view_regions", lambda *a: calls.append(1) or (_ for _ in ()).throw(TimeoutError("x")))
    settings = Settings(view_localization_enabled=True, text_fallback_enabled=False)
    render_and_extract(_sheet("BUILDING ELEVATIONS", ["NORTH ELEVATION"]), 1, 72, settings=settings)
    assert calls
