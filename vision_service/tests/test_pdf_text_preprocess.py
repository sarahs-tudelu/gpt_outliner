import base64
from io import BytesIO
import json

import fitz
from PIL import Image
import pytest

from app.config import Settings
from app.pipeline import pdf_extract, text_preprocess
from app.pipeline.system_context import prepare_classification_context


@pytest.fixture(autouse=True)
def isolate_text_recovery(monkeypatch):
    # OCR and view routing have independent readers; don't call either network
    # with a dummy credential intended for the other reader's test.
    monkeypatch.setenv("CANOPY_VIEW_LOCALIZATION_ENABLED", "false")


def make_pdf(text=False):
    with fitz.open() as pdf:
        page = pdf.new_page(width=400, height=400)
        if text:
            page.insert_text((100, 185), "PERGOLA", fontsize=10)
        return pdf.tobytes()


def test_native_text_context_is_prepared_before_yolo_render(monkeypatch):
    events = []
    prepare = pdf_extract.prepare_classification_context
    pixmap = fitz.Page.get_pixmap
    def prepare_first(bundle):
        assert bundle['texts'][0]['text'] == 'PERGOLA'
        events.append('context')
        return prepare(bundle)
    def render_after(page, *args, **kwargs):
        events.append('render')
        return pixmap(page, *args, **kwargs)
    monkeypatch.setattr(pdf_extract, 'prepare_classification_context', prepare_first)
    monkeypatch.setattr(fitz.Page, 'get_pixmap', render_after)
    monkeypatch.setattr(text_preprocess, 'read_luna_tiles', lambda *_: pytest.fail('Native text must skip Luna'))
    bundle, _ = pdf_extract.render_and_extract(make_pdf(True), 1, 200, settings=Settings())
    assert events == ['context', 'render']
    assert bundle['text_preprocessing']['status'] == 'native'


@pytest.mark.parametrize('rotation,expected', [(90, [85,100,100,300]), (180,[100,85,300,100]), (270,[200,100,215,300])])
def test_rotated_native_text_and_leaders_share_the_rendered_page_frame(rotation, expected):
    with fitz.open() as pdf:
        page = pdf.new_page(width=400,height=300)
        page.insert_text((100,185),'CANOPY',fontsize=10)
        page.draw_rect(fitz.Rect(100,200,300,215))
        page.set_rotation(rotation)
        bundle,png = pdf_extract.render_and_extract(pdf.tobytes(),1,72,settings=Settings())
    assert bundle['closed_paths'][0]['bbox'] == expected
    assert bundle['page_rotation'] == rotation
    assert bundle['coordinate_space'] == 'rendered_page_points'
    text = bundle['classification_context']['anchors'][0]['bbox_pdf']
    image = Image.open(BytesIO(png)).convert('RGB')
    crop = image.crop(tuple(text))
    assert any(min(pixel) < 100 for pixel in crop.getdata())
    for line in bundle['lines']:
        assert expected[0] <= line['x1'] <= expected[2] and expected[1] <= line['y1'] <= expected[3]


def test_textless_pdf_luna_reading_precedes_yolo_render(monkeypatch):
    events = []
    monkeypatch.setenv('OPENAI_API_KEY', 'test-only-key')
    pixmap = fitz.Page.get_pixmap
    def render(page, *args, **kwargs):
        events.append('render')
        return pixmap(page, *args, **kwargs)
    def read(tiles, settings):
        assert settings.text_fallback_model == 'gpt-5.6-luna'
        events.append('luna')
        return {'lines':[{'tile_id':tiles[0]['id'],'text':'PERGOLA','bbox':[250,425,450,455]}]}
    monkeypatch.setattr(fitz.Page, 'get_pixmap', render)
    monkeypatch.setattr(text_preprocess, 'read_luna_tiles', read)
    bundle, png = pdf_extract.render_and_extract(make_pdf(), 1, 200, settings=Settings())
    assert events == ['render','luna','render']
    assert png.startswith(b'\x89PNG')
    assert bundle['texts'][0]['bbox'] == [100,170,180,182]
    assert bundle['texts'][0]['source'] == 'luna_vision'
    assert bundle['classification_context']['anchors'][0]['weak_anchor']
    assert bundle['text_preprocessing']['recovered_text_lines'] == 1


def test_cpu_preprocessing_reuses_extraction_endpoint_credential(monkeypatch):
    from app.services import runpod_inference
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    calls = []
    def remote(tiles, settings):
        calls.append(settings.runpod_endpoint_id)
        return {'lines':[{'tile_id':tiles[0]['id'],'text':'CANOPY','bbox':[250,425,450,455]}]}
    monkeypatch.setattr(runpod_inference, 'run_remote_text_anchors', remote)
    bundle, _ = pdf_extract.render_and_extract(make_pdf(), 1, 200, settings=Settings(
        runpod_serverless_enabled=True,runpod_api_key='test',runpod_endpoint_id='1b6u4h2ucsnxqp'))
    assert calls == ['1b6u4h2ucsnxqp']
    assert bundle['text_preprocessing']['provider'] == 'runpod_extraction'
    assert bundle['classification_context']['anchors'][0]['text'] == 'CANOPY'


def test_luna_failure_preserves_render_and_marks_review(monkeypatch):
    from app.pipeline.runner import _classified_detection
    from app.pipeline.coordinates import rect_polygon
    monkeypatch.setenv('OPENAI_API_KEY', 'test')
    def fail(*_): raise TimeoutError('test')
    monkeypatch.setattr(text_preprocess, 'read_luna_tiles', fail)
    bundle, png = pdf_extract.render_and_extract(make_pdf(), 1, 200, settings=Settings())
    assert png and bundle['text_preprocessing']['status'] == 'failed'
    candidate = {'bbox_pdf':[100,200,300,215],'polygon_pdf':rect_polygon([100,200,300,215]),'source':'yolo','yolo_score':.99,'score':.99}
    assert _classified_detection(candidate,bundle)['needs_review']


@pytest.mark.parametrize('value',[float('nan'),-1,1001,True])
def test_invalid_luna_bounds_are_rejected(value):
    with pytest.raises(ValueError):
        text_preprocess.validate_readings({'lines':[{'tile_id':0,'text':'CANOPY','bbox':[value,10,50,30]}]},[{'id':0}])


def test_native_garbage_glyphs_do_not_suppress_fallback():
    assert not text_preprocess.has_readable_pdf_text([{'text':'\ufffd\ue123\ue124'}])
    assert text_preprocess.has_readable_pdf_text([{'text':'CANOPY'}])


def test_reading_tiles_cover_entire_sheet_and_map_to_pdf():
    with fitz.open() as pdf:
        page = pdf.new_page(width=2592,height=1728)
        tiles = text_preprocess.make_reading_tiles(page)
    assert max(tile['bbox_pdf'][2] for tile in tiles) == 2592
    assert max(tile['bbox_pdf'][3] for tile in tiles) == 1728
    assert min(tile['bbox_pdf'][0] for tile in tiles) == 0
    assert min(tile['bbox_pdf'][1] for tile in tiles) == 0
    assert len(tiles) <= 9


def test_openai_request_uses_luna_structured_spatial_reading(monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY','test')
    def fake_urlopen(req, timeout):
        payload = json.loads(req.data)
        assert payload['model'] == 'gpt-5.6-luna'
        assert payload['store'] is False
        assert payload['text']['format']['strict'] is True
        schema = payload['text']['format']['schema']['properties']['lines']
        assert schema['maxItems'] == 250
        assert schema['items']['properties']['tile_id']['enum'] == [0]
        bounds = schema['items']['properties']['bbox']['items']
        assert bounds['minimum'] == 0 and bounds['maximum'] == 1000
        output = {'status':'completed','output':[{'content':[{'type':'output_text','text':json.dumps({'lines':[{'tile_id':0,'text':'CANOPY','bbox':[20,20,200,60]}]})}]}]}
        return BytesIO(json.dumps(output).encode())
    monkeypatch.setattr(text_preprocess.request,'urlopen',fake_urlopen)
    assert text_preprocess.read_luna_tiles([{'id':0,'png_base64':'test'}],Settings())['lines'][0]['text'] == 'CANOPY'


def test_remote_text_model_mismatch_is_rejected(monkeypatch):
    from app.services import runpod_inference
    monkeypatch.setattr(runpod_inference,'_post_runpod',lambda *_:{'status':'COMPLETED','output':{'model':'different','lines':[]}})
    with pytest.raises(RuntimeError,match='different text-reading model'):
        runpod_inference.run_remote_text_anchors([{'id':0}],Settings(runpod_serverless_enabled=True,runpod_api_key='test',runpod_endpoint_id='gpu'))


def test_luna_anchor_reaches_strict_classification_before_yolo(monkeypatch,tmp_path):
    from app.models import JobConfig, JobRecord
    from app.pipeline import runner
    from app.pipeline.coordinates import rect_polygon
    from app.state import FileStateStore, utc_now
    from app.storage import LocalObjectStorage
    monkeypatch.setenv('OPENAI_API_KEY','test')
    events = []
    def read(tiles,_settings):
        events.append('luna')
        return {'lines':[{'tile_id':tiles[0]['id'],'text':'PERGOLA','bbox':[250,425,450,455]}]}
    def yolo(_image,bundle,*_args,**_kwargs):
        assert bundle['classification_context']['anchors'][0]['text'] == 'PERGOLA'
        events.append('yolo')
        box = [100,200,300,240]
        return [{'source':'yolo','vision_class':'slat_array','bbox_pdf':box,'bbox_px':box,
                 'polygon_pdf':rect_polygon(box),'score':.9,'yolo_score':.9}],[]
    monkeypatch.setattr(text_preprocess,'read_luna_tiles',read)
    monkeypatch.setattr(runner,'run_yolo_segmentation',yolo)
    settings = Settings(data_dir=tmp_path,yolo_enabled=True)
    storage = LocalObjectStorage(settings.object_root)
    state = FileStateStore(settings.state_path)
    storage.put_bytes('input.pdf',make_pdf(),'application/pdf')
    config = JobConfig(job_id='scan',pdf_key='input.pdf',dpi=200,sam_mode='vision_yolo')
    state.put(JobRecord(job_id='scan',config=config,created_at=utc_now(),updated_at=utc_now()).model_dump(mode='json'))
    output = runner.run_pipeline_job('scan',settings,storage,state,model_path_override=tmp_path/'model.pt')
    assert events == ['luna','yolo']
    properties = output['features'][0]['properties']
    assert properties['system_type'] == 'pergola'
    assert properties['needs_review']
    assert properties['diagnostics']['text_anchors'][0]['source'] == 'luna_vision'
    assert state.get('scan')['metrics']['text_preprocessing']['status'] == 'recovered'


def test_gpu_text_operation_uses_luna_without_loading_yolo(monkeypatch):
    from workers.runpod import handler
    buffer = BytesIO()
    Image.new('RGB',(32,32),'white').save(buffer,format='PNG')
    tile = {'id':0,'png_base64':base64.b64encode(buffer.getvalue()).decode()}
    monkeypatch.setattr(handler,'read_luna_tiles',lambda *_:{'model':'gpt-5.6-luna','lines':[]})
    monkeypatch.setattr(handler,'_decode_pdf',lambda *_:pytest.fail('Text operation must not load a PDF/YOLO checkpoint'))
    assert handler.handler({'input':{'operation':'canopy_text_anchors','tiles':[tile]}})['model'] == 'gpt-5.6-luna'
