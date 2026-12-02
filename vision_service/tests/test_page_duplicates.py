import asyncio
import hashlib
from copy import deepcopy
from io import BytesIO

import fitz
import pytest
from fastapi import UploadFile
from fastapi.testclient import TestClient

from app.main import app
from app.pipeline.page_duplicates import find_duplicate_pages, annotate_duplicate_pages
from app.pipeline.document_composer import compose_document
from app.services import documents
from test_multipage_documents import service, feature
from test_native_preparation import native_input


def duplicate_pdf(change=None):
    with fitz.open() as pdf:
        page = pdf.new_page(width=600, height=400)
        page.insert_text((100, 100), 'A201 CANOPY ELEVATION')
        for i in range(30):
            page.draw_line((100, 110 + i), (300, 110 + i))
        content = b''.join(pdf.xref_stream(n) for n in page.get_contents())
        ref = pdf.get_new_xref()
        pdf.update_object(ref, '<<>>')
        pdf.update_stream(ref, content)
        page.set_contents(ref)
        pdf.fullcopy_page(0)
        if change:
            change(pdf, pdf[1])
        return pdf.tobytes()


def test_exact_duplicates_and_subset_keep_original_numbers():
    pdf = duplicate_pdf()
    index = find_duplicate_pages(pdf, [1, 2])
    assert index['unique_page_count'] == 1
    assert index['groups'][0]['source_page_numbers'] == [1, 2]
    assert find_duplicate_pages(pdf, [2])['groups'][0]['canonical_page_number'] == 2


@pytest.mark.parametrize('change', [
    lambda pdf, page: page.insert_text((100, 200), 'REVISED'),
    lambda pdf, page: page.set_rotation(90),
    lambda pdf, page: page.set_cropbox(fitz.Rect(0, 0, 500, 400)),
    lambda pdf, page: page.add_text_annot((50, 50), 'Revision'),
    lambda pdf, page: page.draw_line((100, 200), (110, 200)),
])
def test_changed_content_geometry_or_annotations_are_not_duplicates(change):
    assert find_duplicate_pages(duplicate_pdf(change), [1, 2])['unique_page_count'] == 2


def test_same_stream_with_different_font_resources_stays_separate():
    def change(pdf, page):
        font = page.insert_font(fontname='cour')
        resource = pdf.get_new_xref()
        pdf.update_object(resource, f'<</Font<</helv {font} 0 R>>>>')
        pdf.xref_set_key(page.xref, 'Resources', f'{resource} 0 R')
    assert find_duplicate_pages(duplicate_pdf(change), [1, 2])['unique_page_count'] == 2


def test_invisible_navigation_links_do_not_duplicate_the_drawing():
    def change(pdf, page):
        page.insert_link({'kind': fitz.LINK_URI, 'from': fitz.Rect(10, 10, 20, 20), 'uri': 'https://example.com'})
        page = pdf.reload_page(page)
        pdf.xref_set_key(page.get_links()[0]['xref'], 'Border', '[0 0 0]')
    pdf = duplicate_pdf(change)
    assert find_duplicate_pages(pdf, [1, 2])['unique_page_count'] == 1


def test_visible_link_border_is_not_ignored():
    def change(pdf, page):
        page.insert_link({'kind': fitz.LINK_URI, 'from': fitz.Rect(10, 10, 20, 20), 'uri': 'https://example.com'})
        page = pdf.reload_page(page)
        link = page.get_links()[0]
        pdf.xref_set_key(link['xref'], 'Border', '[0 0 2]')
    assert find_duplicate_pages(duplicate_pdf(change), [1, 2])['unique_page_count'] == 2


def test_reviewed_graphic_variant_requires_explicit_review():
    def change(pdf, page):
        base = b''.join(pdf.xref_stream(n) for n in page.get_contents())
        ref = pdf.get_new_xref()
        pdf.update_object(ref, '<<>>')
        pdf.update_stream(ref, b'q\n' + base + b'Q\nq 1 0 0 RG 100 100 m 200 200 l S Q\n')
        page.set_contents(ref)
    pdf = duplicate_pdf(change)
    assert find_duplicate_pages(pdf, [1, 2])['unique_page_count'] == 2
    index = find_duplicate_pages(pdf, [1, 2], reviewed_markup_pairs=((1, 2),))
    assert index['unique_page_count'] == 1
    assert index['groups'][0]['kind'] == 'markup_variant'


def test_corrected_copy_is_representative_and_alternate_results_survive():
    pages = [{'page_number': n, 'status': 'completed', 'features': [feature(f'det-{n}')],
              'view_family': 'elevation', 'job': {'logs': ['Manual corrections saved.'] if n == 2 else []}}
             for n in (1, 2)]
    annotate_duplicate_pages(pages, find_duplicate_pages(duplicate_pdf(), [1, 2]))
    assert pages[0]['duplicate_of_page'] == 2
    assert pages[1]['duplicate_of_page'] is None
    result = compose_document(pages)
    assert result['system_summary']['physical_canopy_systems'] == 1
    assert len(result['pages']) == 2
    assert result['pages'][0]['features'][0]['id'] == 'det-1'
    assert result['pages'][0]['excluded_from_system_count']


def test_new_exact_duplicates_dispatch_once_and_original_preview_is_available(service):
    store, state, sent = service
    with TestClient(app) as client:
        response = client.post('/documents', files={'file': ('copies.pdf', duplicate_pdf(), 'application/pdf')},
                               data={'sam_mode': 'geometry_only'})
        assert response.status_code == 200, response.text
        doc = response.json()
        assert len(doc['pages']) == len(sent) == 1
        assert doc['pages'][0]['source_page_numbers'] == [1, 2]
        preview = client.get(f"/documents/{doc['document_id']}/pages/2/drawing.svg")
        assert preview.status_code == 200, preview.text


def test_native_duplicates_validate_all_input_before_subsetting(service):
    pdf = duplicate_pdf()
    with fitz.open(stream=pdf, filetype='pdf') as document:
        single = fitz.open()
        single.insert_pdf(document, from_page=0, to_page=0)
        payload = native_input(single.tobytes())
    payload.update(source_pdf_sha256=hashlib.sha256(pdf).hexdigest(), pdf_page_count=2, source_page_numbers=[1, 2])
    payload['pages'].append({**deepcopy(payload['pages'][0]), 'page_number': 2})
    before = deepcopy(payload)
    result = asyncio.run(documents._prepare_document(pdf, 'copies.pdf', 'all', 200, 'geometry_only', [], None, 'auto', native_preparation=payload))
    assert len(result['pages']) == 1
    assert payload == before
    payload['pages'][1]['page_width'] += 1
    with pytest.raises(ValueError, match='page_width'):
        asyncio.run(documents._prepare_document(pdf, 'copies.pdf', 'all', 200, 'geometry_only', [], None, 'auto', native_preparation=payload))


def test_backfill_only_writes_derived_index(service):
    store, state, _ = service
    pdf = duplicate_pdf()
    result = asyncio.run(documents.create_document(UploadFile(filename='copies.pdf', file=BytesIO(pdf)), 'all', 200, 'geometry_only', [], None, 'auto'))
    key = f"jobs/documents/{result['document_id']}/manifest.json"
    manifest = store.get_json(key)
    del manifest['page_deduplication']
    store.put_json(key, manifest)
    job = deepcopy(state.get(result['pages'][0]['job_id']))
    documents.index_document_duplicates(result['document_id'])
    assert store.get_json(key) == manifest
    assert state.get(job['job_id']) == job
    assert store.get_bytes(job['config']['pdf_key']) == pdf
