from app.pipeline.pdf_extract import render_and_extract
from app.pipeline.synthetic import create_synthetic_pdf


def test_pdf_probe_detects_vectors_and_text(tmp_path) -> None:
    pdf = create_synthetic_pdf(tmp_path / "sample.pdf", "multi")
    bundle, png = render_and_extract(pdf.read_bytes(), page_number=1, dpi=144)
    assert png.startswith(b"\x89PNG")
    assert bundle["has_vector_linework"] is True
    assert bundle["has_text"] is True
    assert len(bundle["lines"]) >= 8
    assert len(bundle["closed_paths"]) >= 3
