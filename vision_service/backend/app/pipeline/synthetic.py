from __future__ import annotations

from pathlib import Path

import fitz


def _draw_canopy(page: fitz.Page, bbox: tuple[float, float, float, float], label: str) -> None:
    rect = fitz.Rect(*bbox)
    page.draw_rect(rect, color=(0, 0, 0), fill=(0.86, 0.88, 0.9), width=1.2)
    page.insert_text((bbox[0] + 8, bbox[1] + 18), label, fontsize=8, color=(0.1, 0.1, 0.1))


def create_synthetic_pdf(path: str | Path, variant: str = "multi") -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((36, 36), "SYNTHETIC ARCHITECTURAL CANOPY TEST SHEET", fontsize=12)

    if variant in ("multi", "hanger"):
        _draw_canopy(page, (150, 140, 310, 170), "CANOPY HANGER")
        page.draw_line((180, 70), (180, 140), color=(0, 0, 0), width=0.8)
        page.draw_line((280, 70), (280, 140), color=(0, 0, 0), width=0.8)
        page.draw_line((160, 70), (300, 70), color=(0, 0, 0), width=1.5)

    if variant in ("multi", "post"):
        _draw_canopy(page, (150, 300, 310, 330), "AWNING POST")
        page.draw_line((185, 330), (185, 430), color=(0, 0, 0), width=1.0)
        page.draw_line((280, 330), (280, 430), color=(0, 0, 0), width=1.0)
        page.draw_line((140, 430), (330, 430), color=(0, 0, 0), width=1.5)

    if variant in ("multi", "cantilever"):
        page.draw_line((420, 470), (420, 610), color=(0, 0, 0), width=3.0)
        _draw_canopy(page, (420, 520, 560, 550), "METAL CANOPY")

    if variant == "none":
        page.draw_rect(fitz.Rect(100, 200, 500, 500), color=(0, 0, 0), width=1.0)
        page.insert_text((120, 230), "NO TARGET ON THIS PAGE", fontsize=10)

    doc.save(output)
    doc.close()
    return output
