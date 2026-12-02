from concurrent.futures import ThreadPoolExecutor
import fitz
import pytest
from canopy.db import Ledger
from canopy.pdf import index_pdf, render


def make_pdf(path):
    with fitz.open() as doc:
        p=doc.new_page(width=792,height=612)
        p.insert_text((40,60),'SEE A-201 FOR CANOPY ELEVATION',fontsize=10)
        p.insert_text((690,580),'M101',fontsize=26)
        p=doc.new_page(width=792,height=612)
        p.insert_text((50,70),'NORTH ELEVATION - HANGER ROD CANOPY',fontsize=12)
        p.insert_text((670,580),'A.2.1',fontsize=26)
        doc.fullcopy_page(1)
        doc.save(path)


def test_title_block_outweighs_architectural_cross_reference(tmp_path):
    path=tmp_path/'test.pdf';make_pdf(path)
    pages=index_pdf(path)
    assert pages[0]['sheet_code']=='M101' and pages[0]['architectural'] is False
    assert pages[1]['architectural'] is True
    assert pages[1]['sheet_code']=='A.2.1' and pages[1]['canopy_hits']
    assert pages[2]['duplicate_of']==2


@pytest.mark.parametrize('code',['A101','A-201','A.2.1','A1.01','A-101A'])
def test_common_sheet_codes(tmp_path,code):
    path=tmp_path/'code.pdf'
    with fitz.open() as doc:
        p=doc.new_page();p.insert_text((430,800),code,fontsize=25);doc.save(path)
    assert index_pdf(path)[0]['architectural'] is True


def test_rotation_coordinates_align_with_render(tmp_path):
    path=tmp_path/'rotate.pdf'
    with fitz.open() as doc:
        p=doc.new_page(width=400,height=600);p.insert_text((250,550),'A101',fontsize=20);p.set_rotation(90);doc.save(path)
    p=index_pdf(path)[0]
    image=fitz.Pixmap(render(path,1,600))
    assert (p['width_pt'],p['height_pt'])==(600,400)
    assert (image.width,image.height)==(600,400)
    title=next(line for line in p['lines'] if line['text']=='A101')
    assert 0<title['box']['x0']<.2 and .5<title['box']['y0']<1


def test_parallel_ledger_writes_and_events_are_durable(tmp_path):
    ledger=Ledger(tmp_path);p=ledger.create('test.pdf','abc')
    def append(i):
        ledger.put('evidence',p['id'],i,dict(page=i,observations=[i]))
        ledger.event(p['id'],'evidence',dict(message=str(i)))
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(append,range(40)))
    reopened=Ledger(tmp_path)
    assert len(reopened.rows('evidence',p['id']))==40
    assert len(reopened.events(p['id']))==40


def test_more_than_500_pages_are_indexed(tmp_path):
    path=tmp_path/'large-set.pdf'
    with fitz.open() as doc:
        p=doc.new_page(width=200,height=200)
        p.insert_text((20,40),'ARCHITECTURAL DRAWING SHEET A101',fontsize=8)
        for _ in range(500):
            doc.fullcopy_page(0)
        doc.save(path)
    pages=index_pdf(path)
    assert len(pages)==501 and pages[-1]['number']==501


def test_encrypted_input_is_rejected(tmp_path):
    path=tmp_path/'test.pdf';make_pdf(path)
    encrypted=tmp_path/'encrypted.pdf'
    with fitz.open(path) as doc:
        doc.save(encrypted,encryption=fitz.PDF_ENCRYPT_AES_256,owner_pw='owner',user_pw='secret')
    with pytest.raises(ValueError):index_pdf(encrypted)
