"""Read-only, source-coordinate evidence. No model-generated geometry or scale.

Kept dependency-free apart from PyMuPDF so the same reader can run in VECTRIM.
Coordinates are normalized to the displayed, rotated page, never a screenshot.
"""
import math
from functools import lru_cache
from pathlib import Path

import fitz

VERSION = 1


def compact_evidence(data, vectors=True, limit=150):
    """Keep exact coordinates while avoiding thousands of repeated JSON keys."""
    result = {k:v for k,v in data.items() if k not in ('text', 'segments', 'omitted_segments')}
    result['text_columns'] = ['text','x0','y0','x1','y1']
    result['text'] = [[r['text'], *[round(v,6) for v in r['bounds']]] for r in data['text']]
    if vectors:
        result['segment_columns'] = ['x1','y1','x2','y2']
        result['segments'] = [[*r['start'], *r['end']] for r in data['segments'][:limit]]
        result['omitted_segments'] = data['omitted_segments'] + max(0,len(data['segments'])-limit)
    else:
        result['instruction'] = 'Text/crop evidence for discovery and identity. Vector measurement is a later stage; do not request more crops just to measure here.'
    return result


def validated_bounds(bounds):
    values = [bounds[k] for k in ('x0', 'y0', 'x1', 'y1')]
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
        raise ValueError('Bounds must be finite numbers')
    x0, y0, x1, y1 = values
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError('Bounds must be a positive rectangle inside [0,1]')
    return values


@lru_cache(maxsize=8)
def _page_evidence(path, modified, size, number, vectors):
    with fitz.open(path) as doc:
        if not 1 <= number <= len(doc):
            raise ValueError('Source page not found')
        page = doc[number - 1]
        page.remove_rotation()
        width, height = page.rect.width, page.rect.height
        def point(p):
            return [round(p.x / width, 7), round(p.y / height, 7)]
        def box(r):
            return [r.x0 / width, r.y0 / height, r.x1 / width, r.y1 / height]
        text = []
        for block in page.get_text('dict')['blocks']:
            for line in block.get('lines', []):
                value = ''.join(span['text'] for span in line['spans']).strip()
                if value:
                    text.append(dict(text=value, bounds=box(fitz.Rect(line['bbox']))))
        segments = []
        curves = 0
        for drawing in page.get_drawings() if vectors else []:
            for item in drawing['items']:
                if item[0] == 'l':
                    pairs = [(item[1], item[2])]
                elif item[0] == 're':
                    r = item[1]
                    pairs = [(r.tl, r.tr), (r.tr, r.br), (r.br, r.bl), (r.bl, r.tl)]
                elif item[0] == 'qu':
                    q = item[1]
                    pairs = [(q.ul, q.ur), (q.ur, q.lr), (q.lr, q.ll), (q.ll, q.ul)]
                else:
                    curves += 1
                    continue
                for a, b in pairs:
                    segments.append(dict(start=point(a), end=point(b)))
        return dict(width_pt=width, height_pt=height, text=text, segments=segments, unsupported_curves=curves)


def read_region(path, number, bounds, limit=600, vectors=True):
    """Include horizontal/vertical lines: zero-area Rect.intersects drops them."""
    x0, y0, x1, y1 = validated_bounds(bounds)
    if isinstance(number, bool) or not isinstance(number, int):
        raise ValueError('Page must be an integer')
    path = Path(path).resolve()
    stat = path.stat()
    data = _page_evidence(str(path), stat.st_mtime_ns, stat.st_size, number, vectors)
    def intersects(box):
        return box[2] >= x0 and box[0] <= x1 and box[3] >= y0 and box[1] <= y1
    segments = [row for row in data['segments'] if intersects([
        min(row['start'][0], row['end'][0]), min(row['start'][1], row['end'][1]),
        max(row['start'][0], row['end'][0]), max(row['start'][1], row['end'][1])])]
    text = [row for row in data['text'] if intersects(row['bounds'])]
    return dict(version=VERSION, page=number, bounds=bounds, coordinate_space='displayed_page_normalized',
                width_pt=data['width_pt'], height_pt=data['height_pt'], text=text[:240],
                segments=segments[:limit], omitted_text=max(0, len(text)-240),
                omitted_segments=max(0, len(segments)-limit), unsupported_curves=data['unsupported_curves'],
                instruction='Source evidence only. Select the actual deck, not every line. Narrow the crop if truncated. '
                            'Missing vectors/text are not absence. Verify visually and calibrate each view independently.')
