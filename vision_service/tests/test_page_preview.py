import hashlib
import xml.etree.ElementTree as ET

import fitz
import pytest

from app.services.page_preview import source_page_svg


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_preview_uses_rotated_crop_frame_without_rasterizing_or_modifying_source(rotation):
    with fitz.open() as pdf:
        page = pdf.new_page(width=720, height=480)
        page.draw_rect(fitz.Rect(130, 100, 300, 180))
        page.insert_text((140, 130), "CANOPY")
        page.set_cropbox(fitz.Rect(100, 50, 600, 450))
        page.set_rotation(rotation)
        source = pdf.tobytes()
        width, height = page.rect.width, page.rect.height
    digest = hashlib.sha256(source).hexdigest()
    svg = ET.fromstring(source_page_svg(source, 1))
    assert [float(v) for v in svg.attrib["viewBox"].split()] == [0, 0, width, height]
    assert svg.findall(".//{http://www.w3.org/2000/svg}path")
    assert not svg.findall(".//{http://www.w3.org/2000/svg}image")
    assert hashlib.sha256(source).hexdigest() == digest
