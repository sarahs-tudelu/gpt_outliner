import pytest
import base64
from io import BytesIO

from PIL import Image

from app.config import Settings
from app.pipeline import view_localization as views


def test_layout_retry_preserves_detail_and_uses_position_based_instructions(monkeypatch):
    captured=[]
    def request(content,*args):
        captured.append(content)
        return {}
    monkeypatch.setattr(views,'request_luna_json',request)
    buffer = BytesIO()
    Image.new('RGB', (1000, 700), 'white').save(buffer, format='PNG')
    png = base64.b64encode(buffer.getvalue()).decode('ascii')
    views.read_view_regions({'png_base64':png,'context':{}},Settings())
    views.read_view_regions({'png_base64':png,'context':{'layout_correction':'caption outside'}},Settings())
    assert captured[0][1]['detail']=='high'
    assert captured[1][1]['detail']=='high'
    assert 'POSITION' in captured[0][0]['text']
    assert 'title_block' in captured[0][0]['text']
    assert 'bottom edge is y=1000' in captured[0][0]['text']
    assert captured[0][1]['image_url'].endswith(png)
    assert not captured[1][1]['image_url'].endswith(png)


def test_retry_grid_preserves_frame_and_marks_caption_at_actual_position():
    buffer = BytesIO()
    Image.new('RGB', (1000, 700), 'white').save(buffer, format='PNG')
    original = base64.b64encode(buffer.getvalue()).decode('ascii')
    guided = views._coordinate_guide(original, [{'caption_id':'caption-001','bbox':[410,610,490,630]}])
    with Image.open(BytesIO(base64.b64decode(guided))) as result:
        assert result.size == (1000, 700)
        assert result.getpixel((200, 350)) == (65, 135, 190)
        assert result.getpixel((250, 140)) == (65, 135, 190)
        assert result.getpixel((410, 430)) == (205, 35, 65)
        assert result.getpixel((50, 50)) == (255, 255, 255)
    assert base64.b64decode(original) == buffer.getvalue()


def test_caption_correction_includes_both_boxes_without_accepting_invalid_region():
    candidates=[{'caption_id':'caption-001','bbox':[910,910,980,940]}]
    regions=[{'family':'plan','bbox_pdf':[30,40,600,950]}]
    with pytest.raises(ValueError,match=r'caption bbox=\[910, 910, 980, 940\].*viewport bbox=\[30.0, 40.0, 600.0, 950.0\]'):
        views.validate_caption_checks({'caption_checks':[{'caption_id':'caption-001','role':'view','view_index':0}]},
                                      candidates,regions,1000,1000)
    assert regions[0]['bbox_pdf']==[30,40,600,950]


def test_duplicate_title_in_perimeter_does_not_expand_drawing():
    candidates=[{'caption_id':'caption-001','text':'THIRD FLOOR FRAMING PLAN','bbox':[910,910,980,940]}]
    regions=[{'family':'plan','bbox_pdf':[30,40,600,950]}]
    views.validate_caption_checks({'caption_checks':[{'caption_id':'caption-001','role':'title_block','view_index':None}]},
                                  candidates,regions,1000,1000)
    assert regions[0]['bbox_pdf']==[30,40,600,950]
