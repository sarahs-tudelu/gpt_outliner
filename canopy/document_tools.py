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
        for region in regions:
            validated_bounds(region['bounds'])

        async def evidence(region):
            # The region's text and vectors and its crop are independent PDF jobs; the worker pool bounds how many run.
            data, png = await asyncio.gather(run_pdf(read_region, self.path, region['page'], region['bounds'], 150, vectors),
                                             run_pdf(render, self.path, region['page'], 2400, region['bounds']))
            return [dict(type='input_text', text=json.dumps(compact_evidence(data,vectors),separators=(',',':'))), image_content(png)]

        keys = [json.dumps(region, sort_keys=True) for region in regions]
        # A region repeated in the conversation, or earlier in this call, is answered by reference.
        known = set(seen) if seen is not None else set()
        repeated = []
        for key in keys:
            repeated.append(seen is not None and key in known)
            known.add(key)
        missing = {str(vectors)+key: region for key, region, again in zip(keys, regions, repeated)
                   if not again and str(vectors)+key not in self.cache}
        fresh = dict(zip(missing, await asyncio.gather(*map(evidence, missing.values()))))
        for key, value in fresh.items():
            # Keep image memory bounded across large projects.
            if len(self.cache) >= 24:
                self.cache.pop(next(iter(self.cache)))
            self.cache[key] = value
        result = []
        for key, again in zip(keys, repeated):
            if again:
                result.append(dict(type='input_text', text=f'This exact region is already in your conversation evidence: {key}. Reuse it.'))
                continue
            result.extend(fresh.get(str(vectors)+key) or self.cache[str(vectors)+key])
            if seen is not None:
                seen.add(key)
        return result
