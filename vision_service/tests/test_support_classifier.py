from app.pipeline.candidates import generate_vector_candidates
from app.pipeline.classifier import classify_support
from app.pipeline.pdf_extract import render_and_extract
from app.pipeline.synthetic import create_synthetic_pdf


def _classified(tmp_path, variant: str) -> str:
    pdf = create_synthetic_pdf(tmp_path / f"{variant}.pdf", variant)
    bundle, _ = render_and_extract(pdf.read_bytes(), 1, 144)
    candidates = generate_vector_candidates(bundle)
    assert candidates
    label, _, diagnostics = classify_support(candidates[0], bundle)
    assert diagnostics["needs_review"] in (True, False)
    return label


def test_hanger_rod_classification(tmp_path) -> None:
    assert _classified(tmp_path, "hanger") == "hanger-rod"


def test_post_classification(tmp_path) -> None:
    assert _classified(tmp_path, "post") == "post"


def test_support_absence_does_not_certify_cantilever(tmp_path) -> None:
    assert _classified(tmp_path, "cantilever") == "unknown"


def test_interior_crossing_line_is_not_both_rod_and_post():
    label, _, diagnostics = classify_support({"bbox_pdf": [100, 200, 300, 215]},
        {"lines": [{"x1": 200, "x2": 200, "y1": 100, "y2": 350}]})
    assert label == "unknown"
    assert diagnostics["hanger_rods_detected"] == diagnostics["posts_detected"] == 0


def test_vector_only_conflicting_hints_remain_ambiguous():
    label, _, diagnostics = classify_support({"bbox_pdf": [100, 200, 300, 215]},
        {"lines": [{"x1": 120, "x2": 120, "y1": 100, "y2": 200},
                   {"x1": 250, "x2": 250, "y1": 215, "y2": 350}]})
    assert label == "unknown"
    assert diagnostics["system_type"] == "wall_borne_ambiguous"
    assert diagnostics["needs_review"]
