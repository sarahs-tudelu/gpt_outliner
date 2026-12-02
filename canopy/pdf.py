import base64
import hashlib
import re
from pathlib import Path

import fitz

# Full title-block lines outrank incidental drawing references.
SHEET = re.compile(r'^(?P<discipline>[A-Z]{1,2})[ .-]?(?P<number>\d{1,4}(?:[.-]\d{1,3}){0,2}[A-Z]?)$', re.I)
CANOPY = re.compile(r'\b(canop(?:y|ies)|awnings?|sun[ -]?shades?|hanger[ -]?rods?|tie[ -]?rods?|cantilev(?:er|ered)|canteliever|post[ -]supported|entry[ -]cover|entrance[ -]cover|alumin(?:um|ium)[ -]shade|brise[ -]soleil)\b', re.I)
SCALE = re.compile(r'(?:\d+\s*/\s*\d+|\d+(?:\.\d+)?)\s*(?:["\u2033]|in(?:ch)?(?:es)?)\s*=\s*[^\n]{1,24}|\b1\s*:\s*\d+(?:\.\d+)?\b|\bN\.?T\.?S\.?\b|NOT TO SCALE', re.I)


def box_dict(rect, page):
    r = rect * page.rotation_matrix
    p = page.rect
    return dict(x0=max(0, r.x0/p.width), y0=max(0, r.y0/p.height),
                x1=min(1, r.x1/p.width), y1=min(1, r.y1/p.height))


def pdf_metadata(path: Path):
    """Fast page geometry makes every sheet viewable before OCR finishes."""
    with fitz.open(path) as doc:
        if doc.is_encrypted or not doc.page_count:
            raise ValueError('Use a non-encrypted PDF with at least one page')
        return [dict(number=i+1, sheet_code=None, architectural=None, width_pt=p.rect.width,
                     height_pt=p.rect.height, rotation=p.rotation, text='', text_source='pending',
                     lines=[], canopy_hits=[], scales=[], view_kinds=[], duplicate_of=None,
                     analysis_status='pending', index_status='pending', classification_source='unknown')
                for i, p in enumerate(doc)]


def index_pdf(path: Path, progress=None):
    pages = []
    with fitz.open(path) as doc:
        if doc.is_encrypted:
            raise ValueError('Password-protected PDFs must be unlocked before upload')
        if len(doc) == 0:
            raise ValueError('PDF must contain at least one page')
        duplicates = {}
        for i, page in enumerate(doc):
            if progress:
                progress(dict(kind='indexing', page=i+1, total=len(doc)))
            textpage = page.get_textpage()
            source = 'native'
            text = page.get_text(textpage=textpage)
            if len(text.strip()) < 20:
                try:
                    textpage = page.get_textpage_ocr(dpi=150, full=True)
                    text = page.get_text(textpage=textpage)
                    source = 'ocr'
                except Exception:
                    source = 'vision_needed'
            lines, sheet_candidates, scales = [], [], []
            for block in page.get_text('dict', textpage=textpage)['blocks']:
                for line in block.get('lines', []):
                    content = ''.join(s['text'] for s in line['spans']).strip()
                    if not content:
                        continue
                    box = box_dict(fitz.Rect(line['bbox']), page)
                    if box['x1'] <= box['x0'] or box['y1'] <= box['y0']:
                        continue
                    lines.append(dict(text=content, box=box))
                    match = SHEET.fullmatch(content)
                    if match:
                        size = max(s['size'] for s in line['spans'])
                        # Both title-block position and lettering size matter.
                        score = 3*box['y0'] + 2*box['x0'] + min(size/12, 4)
                        sheet_candidates.append((score, content.upper(), match['discipline'].upper(), box))
                    for scale in SCALE.finditer(content):
                        scales.append(dict(label=scale.group().strip(), box=box))
            best = max(sheet_candidates, default=None)
            sheet_code = best[1] if best else None
            discipline = best[2] if best else None
            # Unknown title block: architectural stays None (unknown), not False.
            architectural = discipline == 'A' if discipline else None
            hits = [line for line in lines if CANOPY.search(line['text'])]
            kinds = []
            for pattern, kind in [(r'\bELEVATIONS?\b', 'elevation'),
                                  (r'\b(?:ROOF|FLOOR|FOUNDATION|REFLECTED CEILING|SITE) PLAN\b', 'plan'),
                                  (r'\b(?:WALL|BUILDING) SECTIONS?\b', 'section'),
                                  (r'\bDETAILS?\b', 'detail')]:
                if re.search(pattern, text, re.I):
                    kinds.append(kind)
            thumb = page.get_pixmap(matrix=fitz.Matrix(300/max(page.rect.width, page.rect.height), 300/max(page.rect.width, page.rect.height)), alpha=False)
            digest = hashlib.sha256(thumb.samples + text.encode()).hexdigest()
            duplicate_of = duplicates.get(digest)
            duplicates[digest] = duplicate_of or i+1
            pages.append(dict(number=i+1, sheet_code=sheet_code, architectural=architectural,
                              width_pt=page.rect.width, height_pt=page.rect.height, rotation=page.rotation,
                              text=text, text_source=source, lines=lines, canopy_hits=hits,
                              scales=scales, view_kinds=kinds, digest=digest, duplicate_of=duplicate_of,
                              analysis_status='pending', index_status='complete', classification_source='title_block' if best else 'unknown'))
            if progress:
                progress(dict(kind='page', page=pages[-1], total=len(doc)))
    return pages


def render(path: Path, number: int, max_dimension=2400, clip=None):
    with fitz.open(path) as doc:
        page = doc[number-1]
        # Remove rotation in this disposable document to align displayed geometry
        # and crop coordinates with the canonical top-left page coordinate space.
        page.remove_rotation()
        rect = page.rect
        if clip:
            rect = fitz.Rect(clip['x0']*rect.width, clip['y0']*rect.height,
                             clip['x1']*rect.width, clip['y1']*rect.height)
        factor = min(5, max_dimension/max(rect.width, rect.height))
        return page.get_pixmap(matrix=fitz.Matrix(factor, factor), clip=rect, alpha=False).tobytes('png')


def image_content(data):
    return dict(type='input_image', image_url='data:image/png;base64,' + base64.b64encode(data).decode(), detail='high')


def annotate_pdf(path, systems):
    with fitz.open(path) as doc:
        for page in doc:
            page.remove_rotation()
        for system in systems:
            for outline in system.get('outlines', []):
                page = doc[outline['page']-1]
                points = [fitz.Point(p['x']*page.rect.width, p['y']*page.rect.height) for p in outline['points']]
                annotation = page.add_polygon_annot(points)
                annotation.set_colors(stroke=(.18, .48, .38))
                basis = outline.get('basis') or ('Approximate location' if outline.get('approximate') else '')
                annotation.set_info(title=system['id'], content=f"{system['name']} | {system['review_status']}\n{basis}")
                annotation.update()
            for m in system.get('measurements', []):
                if not m.get('page'):
                    continue
                page = doc[m['page']-1]
                a, b = m.get('start'), m.get('end')
                w, h = page.rect.width, page.rect.height
                if a and b:
                    annotation = page.add_line_annot(fitz.Point(a['x']*w, a['y']*h), fitz.Point(b['x']*w, b['y']*h))
                elif (m.get('citation') or {}).get('page') == m['page']:
                    # Printed and schedule values from the take-off cite the text that prints them instead of endpoints.
                    c = m['citation']['box']
                    annotation = page.add_rect_annot(fitz.Rect(c['x0']*w, c['y0']*h, c['x1']*w, c['y1']*h))
                else:
                    continue
                annotation.set_colors(stroke=(.82, .36, .13))
                annotation.set_info(title=f"{system['id']} {m['kind']}", content=f"{m.get('value_mm')} mm | {m['status']} | {m['method']}\n{m['basis']}")
                annotation.update()
        return doc.tobytes(garbage=3, deflate=True)
