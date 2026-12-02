import asyncio
import json

from .document_geometry import read_region, validated_bounds, compact_evidence
from .pdf import image_content, render
from .pdf_worker import run_pdf

VERSION = 2
TOOL = dict(type='function', name='inspect_pdf_regions', strict=True,
    description='Read exact native PDF text/straight vector endpoints and high-resolution crops. Request only needed views; batch independent regions. Coordinates are full displayed page normalized, not crop-relative. Never infer real dimensions from pixels.',
    parameters=dict(type='object', additionalProperties=False, properties={
        'regions': dict(type='array', minItems=1, maxItems=6, items=dict(type='object', additionalProperties=False,
            properties={'page': dict(type='integer', minimum=1), 'bounds': dict(type='object', additionalProperties=False,
                properties={k:dict(type='number', minimum=0, maximum=1) for k in ('x0','y0','x1','y1')},
                required=['x0','y0','x1','y1'])}, required=['page','bounds']))}, required=['regions']))


class DocumentTools:
    def __init__(self, path):
        self.path = path
        self.cache = {}

    async def inspect(self, arguments, *, vectors=True, seen=None):
        regions = arguments.get('regions')
        if not isinstance(regions, list) or not 1 <= len(regions) <= 6:
            raise ValueError('Request between one and six regions')
        result = []
        for region in regions:
            validated_bounds(region['bounds'])
            key = json.dumps(region, sort_keys=True)
            if seen is not None and key in seen:
                result.append(dict(type='input_text', text=f'This exact region is already in your conversation evidence: {key}. Reuse it.'))
                continue
            key = str(vectors)+key
            if key not in self.cache:
                data = await run_pdf(read_region, self.path, region['page'], region['bounds'], 150, vectors)
                png = await run_pdf(render, self.path, region['page'], 2400, region['bounds'])
                # Keep image memory bounded across large projects.
                if len(self.cache) >= 24:
                    self.cache.pop(next(iter(self.cache)))
                self.cache[key] = [dict(type='input_text', text=json.dumps(compact_evidence(data,vectors),separators=(',',':'))), image_content(png)]
            result.extend(self.cache[key])
            if seen is not None:
                seen.add(json.dumps(region, sort_keys=True))
        return result
