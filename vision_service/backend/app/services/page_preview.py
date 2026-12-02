"""Display the source drawing at its original PDF dimensions, independent of inference DPI."""
from __future__ import annotations

import fitz
from fastapi import HTTPException

from ..pipeline.document_context import NATIVE_PDF_LOCK, open_source_pdf


def source_page_svg(pdf_bytes: bytes, page_number: int) -> bytes:
    # The page's rotated/cropped display frame is the same frame used by the
    # PDF-space detector polygons. No raster or detector rescaling is involved.
    with NATIVE_PDF_LOCK, open_source_pdf(pdf_bytes) as pdf:
        if page_number < 1 or page_number > pdf.page_count:
            raise HTTPException(404, "Drawing page not found.")
        return pdf[page_number - 1].get_svg_image(text_as_path=True).encode("utf-8")
