import hashlib
import json
from copy import deepcopy

import fitz
import pytest

from app.pipeline import document_context, text_preprocess, view_localization
from app.pipeline.native_preparation import NATIVE_INPUT_SCHEMA
from app.queue import QueueMessage
from workers.geometry import worker
from test_queued_document_preparation import queued_service, source_pdf


def native_input(pdf):
    with fitz.open(stream=pdf, filetype='pdf') as document:
        page = document[0]
        texts = []
        for block in page.get_text('dict', flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES)['blocks']:
            for line in block.get('lines', []):
                texts.append({'text': ' '.join(span['text'] for span in line['spans']),
                              'bbox': list(fitz.Rect(line['bbox']) * page.rotation_matrix), 'source': 'pdf_text'})
        return {'schema': NATIVE_INPUT_SCHEMA, 'coordinate_space': 'rotated_pdf_points',
                'source_pdf_sha256': hashlib.sha256(pdf).hexdigest(), 'source_page_numbers': [1],
                'pdf_page_count': 1, 'pages': [{'page_number': 1, 'texts': texts,
                    'page_width': page.rect.width, 'page_height': page.rect.height, 'rotation': page.rotation,
                    'embedded_images_count': len(page.get_images(full=True))}]}


def test_queued_native_handoff_reuses_text_before_recovery_and_localization(queued_service, monkeypatch):
    client, store, state, queue, sent, deleted, config = queued_service
    pdf = source_pdf()
    prepared = native_input(pdf)
    assert client.get('/health').json()['native_input_schema'] == NATIVE_INPUT_SCHEMA
    response = client.post('/documents', files={
        'file': ('drawing.pdf', pdf, 'application/pdf'),
        'native_preparation': ('native.json', json.dumps(prepared), 'application/json'),
    }, data={'defer_preparation': 'true', 'sam_mode': 'geometry_only'})
    assert response.status_code == 202, response.text
    result = response.json()
    assert result['native_input_schema'] == NATIVE_INPUT_SCHEMA
    assert result['pages'] == []
    monkeypatch.setattr(fitz.Page, 'get_text', lambda *_a, **_kw: pytest.fail('Native extraction repeated'))
    calls = []
    def recover(page, bundle, settings):
        assert bundle['texts'] == prepared['pages'][0]['texts']
        calls.append('recover')
    def prepare(page, bundle, settings):
        assert calls == ['recover']
        assert bundle['document_context']['pages'][0]['labels']
        calls.append('prepare')
        return {'fixture': True}
    def localize(bundle, payload, settings):
        assert calls == ['recover', 'prepare']
        assert payload == {'fixture': True}
        calls.append('localize')
    monkeypatch.setattr(text_preprocess, 'recover_pdf_text', recover)
    monkeypatch.setattr(view_localization, 'prepare_view_localization', prepare)
    monkeypatch.setattr(view_localization, 'localize_prepared_views', localize)
    worker._process_message(QueueMessage(sent.pop(), 'native'), queue, config, store, state)
    current = client.get(f"/documents/{result['document_id']}").json()
    assert current['status'] == 'queued', current
    assert calls == ['recover', 'prepare', 'localize']
    assert len(sent) == 1
    context = store.get_json(f"jobs/documents/{result['document_id']}/context.json")
    assert context['native_preparation']['source'] == 'vectrim'
    assert context['pages'][0]['inference_texts'] == prepared['pages'][0]['texts']


@pytest.mark.parametrize('field,value', [
    ('schema', 'old'), ('source_pdf_sha256', 'wrong'), ('source_page_numbers', [2]),
    ('coordinate_space', 'image_px'), ('pdf_page_count', 2),
])
def test_mismatched_native_input_fails_before_preprocessing(field, value):
    pdf = source_pdf()
    prepared = native_input(pdf)
    prepared[field] = value
    with pytest.raises(ValueError, match='Invalid native preparation'):
        document_context.extract_document_context(pdf, [1], native_preparation=prepared)


@pytest.mark.parametrize('mutation', ['dimensions', 'rotation', 'nonfinite', 'source', 'page', 'images'])
def test_invalid_coordinate_and_text_provenance_is_rejected(mutation):
    pdf = source_pdf()
    prepared = native_input(pdf)
    page = prepared['pages'][0]
    if mutation == 'dimensions': page['page_width'] += 1
    if mutation == 'rotation': page['rotation'] = 90
    if mutation == 'page': page['page_number'] = True
    if mutation == 'images': page['embedded_images_count'] += 1
    if mutation == 'nonfinite': page['texts'][0]['bbox'][0] = float('nan')
    if mutation == 'source': page['texts'][0]['source'] = 'luna_vision'
    with pytest.raises(ValueError, match='Invalid native preparation'):
        document_context.extract_document_context(pdf, [1], native_preparation=prepared)


def test_rotated_prepared_text_matches_standalone_outliner():
    with fitz.open(stream=source_pdf(), filetype='pdf') as pdf:
        pdf[0].set_rotation(90)
        source = pdf.tobytes()
    prepared = native_input(source)
    before = deepcopy(prepared)
    actual = document_context.extract_document_context(source, [1], native_preparation=prepared)
    expected = document_context.extract_document_context(source, [1])
    assert actual['pages'] == expected['pages']
    assert prepared == before


def test_bad_checksum_is_visible_in_queue_and_creates_no_inference_jobs(queued_service):
    client, store, state, queue, sent, _, config = queued_service
    pdf = source_pdf()
    prepared = native_input(pdf)
    prepared['source_pdf_sha256'] = 'wrong'
    response = client.post('/documents', files={
        'file': ('drawing.pdf', pdf, 'application/pdf'),
        'native_preparation': ('native.json', json.dumps(prepared), 'application/json'),
    }, data={'defer_preparation': 'true', 'sam_mode': 'geometry_only'})
    document_id = response.json()['document_id']
    worker._process_message(QueueMessage(sent.pop(), 'bad'), queue, config, store, state)
    result = client.get(f'/documents/{document_id}').json()
    assert result['status'] == 'failed' and 'checksum' in result['error']
    assert sent == []


def test_native_input_requires_queue_and_rejects_unsupported_schema(queued_service):
    client = queued_service[0]
    files = {'file': ('drawing.pdf', source_pdf(), 'application/pdf'),
             'native_preparation': ('native.json', '{"schema":"old"}', 'application/json')}
    assert client.post('/documents', files=files).status_code == 400
    assert client.post('/documents', files=files, data={'defer_preparation': 'true'}).status_code == 400
