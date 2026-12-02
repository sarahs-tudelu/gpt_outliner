from pathlib import Path

from PIL import Image
import pytest

from app.config import Settings
from app.pipeline import runner, view_localization
from app.pipeline.document_context import extract_document_context
from app.pipeline.drawing_views import routed_drawing_windows
from app.pipeline.pdf_extract import render_and_extract
from test_view_localization import mixed_pdf


def test_failed_split_is_shared_and_both_checkpoints_cover_the_entire_page(monkeypatch, tmp_path):
    monkeypatch.setenv('OPENAI_API_KEY', 'fixture')
    attempts = []
    def fail(*_):
        attempts.append(1)
        raise TimeoutError('split unavailable')
    monkeypatch.setattr(view_localization, 'read_view_regions', fail)
    settings = Settings(view_localization_enabled=True, text_fallback_enabled=False,
                        yolo_enabled=True, runpod_model_catalog_enabled=False,
                        yolo_model_path=tmp_path / 'elevation.pt', yolo_plan_model_path=tmp_path / 'plan.pt')
    settings.yolo_model_path.touch()
    settings.yolo_plan_model_path.touch()
    pdf = mixed_pdf()
    context = extract_document_context(pdf, [1], settings=settings)
    assert context['pages'][0]['view_routing']['detector_families'] == ['elevation', 'plan']
    bundle, _ = render_and_extract(pdf, 1, 72, settings=settings, document_context=context)
    assert len(attempts) == 1
    assert 'view_regions' not in bundle
    seen = []
    def infer(image, data, _settings, model_path):
        windows = routed_drawing_windows(*image.size, data)
        assert any((w.x0, w.y0, w.x1, w.y1) == (0, 0, 800, 500) for w, _, _ in windows)
        seen.append((data['view_family'], Path(model_path).name))
        return [], []
    monkeypatch.setattr(runner, 'run_yolo_segmentation', infer)
    _, _, metrics = runner.run_routed_yolo_parts(Image.new('RGB', (800, 500)), bundle, settings)
    assert seen == [('elevation', 'elevation.pt'), ('plan', 'plan.pt')]
    assert len(metrics['detector_models']) == 2
    for family in ['plan', 'elevation']:
        assert view_localization.routed_family(bundle, family)['detector_families'] == [family]


def test_four_mixed_viewports_include_small_untitled_insets_with_the_correct_model(monkeypatch, tmp_path):
    regions = view_localization.validate_regions({'complete': True, 'views': [
        {'family': 'plan', 'title': 'FLOOR PLAN', 'bbox': [0, 0, 600, 500]},
        {'family': 'elevation', 'title': 'NORTH ELEVATION', 'bbox': [0, 500, 600, 1000]},
        {'family': 'elevation', 'title': 'WALL SECTION', 'bbox': [600, 0, 1000, 700]},
        {'family': 'plan', 'title': '', 'bbox': [600, 700, 1000, 1000]},
    ]}, 800, 500)
    settings = Settings(yolo_enabled=True, runpod_model_catalog_enabled=False,
                        yolo_model_path=tmp_path / 'elevation.pt', yolo_plan_model_path=tmp_path / 'plan.pt')
    settings.yolo_model_path.touch()
    settings.yolo_plan_model_path.touch()
    seen = {}
    def infer(image, bundle, _settings, model_path):
        for window, strategy, region in routed_drawing_windows(*image.size, bundle):
            assert region['family'] == bundle['view_family'] == Path(model_path).stem
            x0, y0, x1, y1 = region['bbox_pdf']
            assert x0 <= window.x0 < window.x1 <= x1
            assert y0 <= window.y0 < window.y1 <= y1
            if strategy == 'full_context':
                assert [window.x0, window.y0, window.x1, window.y1] == region['bbox_pdf']
                seen[region['id']] = bundle['view_family']
        return [], []
    monkeypatch.setattr(runner, 'run_yolo_segmentation', infer)
    runner.run_routed_yolo_parts(Image.new('RGB', (800, 500)),
        {'page_width': 800, 'page_height': 500, 'view_regions': regions}, settings)
    assert seen == {'view-001': 'plan', 'view-002': 'elevation', 'view-003': 'elevation', 'view-004': 'plan'}


def test_fallback_does_not_silently_substitute_elevation_when_the_plan_model_is_missing(monkeypatch, tmp_path):
    elevation = tmp_path / 'elevation.pt'
    elevation.touch()
    bundle = {'view_localization': {'status': 'full_page_fallback'}, 'page_width': 800, 'page_height': 500}
    monkeypatch.setattr(runner, 'run_yolo_segmentation', lambda *_a, **_kw: ([], []))
    with pytest.raises(RuntimeError, match='No plan_v1 checkpoint'):
        runner.run_routed_yolo_parts(Image.new('RGB', (800, 500)), bundle,
            Settings(yolo_enabled=True, yolo_model_path=elevation, yolo_plan_model_path=None, runpod_model_catalog_enabled=False))
