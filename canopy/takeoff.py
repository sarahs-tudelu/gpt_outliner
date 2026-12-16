"""The take-off: one conversation (gpt-6.1-sol by default) reads the whole drawing set the way an estimator does (text
first, images only where needed) and returns each canopy's measurements with a source for every value. The server then
checks every source against the PDF before a value is accepted. A backup reviewer works only on the values it could not
accept.

Why: on 2026-11-05 Codex working this way matched the staged per-canopy pipeline's accuracy on Stavola and CFA Fishkill
at about half and under a third of its cost, and conversation mode then did the same on CFA Fishkill and self-storage.
One conversation keeps its context cached; the pipeline opened a separate conversation per canopy with full sheet
images. The pipeline was removed on 2026-11-10.
"""
import asyncio
import copy
import hashlib
import json
import math
import re
import time
from dataclasses import dataclass

import fitz
from openai.lib._parsing._responses import type_to_text_format_param
from pydantic import ValidationError

from .agents import PROMPTS, AgentError, wire
from .config import settings
from .vision import evidence_context
from .document_tools import TOOL as INSPECT, VERSION as DOCUMENT_TOOLS, DocumentTools
from .measure import DIMENSION, dimension_in, dimension_mm, distance, scale_ratio
from .pdf import SCALE, image_content
from .schemas import Takeoff, TakeoffReview
from .scaled_evidence import CALIBRATION_QUALIFIER, QUANTITY, TYPICAL

VERSION = 1
FORMAT = type_to_text_format_param(Takeoff)  # the strict JSON schema the SDK would send for text_format=Takeoff
FORMATS = {Takeoff: FORMAT, TakeoffReview: type_to_text_format_param(TakeoffReview)}
SEARCH_LIMIT, READ_LIMIT, HIT_LIMIT = 80, 300, 200
KINDS = ('width', 'projection', 'fascia')
PERGOLA_KINDS, OPTIONAL = ('height', 'spacing'), {'spacing'}  # spacing is not given on every set
BOUNDS = dict(type='object', additionalProperties=False, required=['x0', 'y0', 'x1', 'y1'],
              properties={k: dict(type='number', minimum=0, maximum=1) for k in ('x0', 'y0', 'x1', 'y1')})
SEARCH = dict(type='function', name='search_text', strict=True,
    description='Search the PDF text layer of every page, or of the listed pages, with a case-insensitive regular expression. '
                'Returns matching lines with page, sheet code and normalized full-page box. Text drawn as graphics is not searchable.',
    parameters=dict(type='object', additionalProperties=False, required=['pattern', 'pages'], properties={
        'pattern': dict(type='string'),
        'pages': {'anyOf': [dict(type='array', items=dict(type='integer', minimum=1)), dict(type='null')]}}))
READ = dict(type='function', name='read_text', strict=True,
    description='Text-layer lines of one page, or of a region of it (normalized full-page bounds), in reading order with boxes.',
    parameters=dict(type='object', additionalProperties=False, required=['page', 'bounds'], properties={
        'page': dict(type='integer', minimum=1), 'bounds': {'anyOf': [BOUNDS, dict(type='null')]}}))
PAGES = dict(type='function', name='view_pages', strict=True,
    description='One contact-sheet image of up to 12 whole pages, each labeled with its page number and sheet code, '
                'to scan for canopies that the text does not mention.',
    parameters=dict(type='object', additionalProperties=False, required=['pages'], properties={
        'pages': dict(type='array', minItems=1, maxItems=12, items=dict(type='integer', minimum=1))}))
TOOLS = [SEARCH, READ, PAGES, INSPECT]
FINAL = ('Tool budget reached. Return the final take-off now from the evidence you have; '
         'leave unresolved values null and say why in notes.')
NUDGE = 'Continue: use the tools if you need more evidence, otherwise return the take-off in the required format.'


def box_row(box):
    return [round(box[k], 5) for k in ('x0', 'y0', 'x1', 'y1')]


def reading_key(line):
    return round((line['box']['y0']+line['box']['y1'])/2/.003), line['box']['x0']


class Reader:
    """The conversation's tools: the indexed text layer plus rendered images and native vectors of the source PDF."""

    def __init__(self, path, pages):
        self.path = path
        self.pages = {p['number']: p for p in pages}
        self.tools = DocumentTools(path)
        self.seen = set()

    def sheet(self, number):
        return self.pages[number].get('sheet_code') or ''

    def search(self, pattern, pages=None):
        try:
            rx = re.compile(pattern, re.I)
        except re.error as exc:
            return f'Invalid regular expression: {exc}'
        numbers = [n for n in (pages or sorted(self.pages)) if n in self.pages and not self.pages[n].get('duplicate_of')]
        hits = [(n, l) for n in numbers for l in self.pages[n].get('lines') or [] if rx.search(l['text'])]
        return json.dumps(dict(columns=['page', 'sheet', 'text', 'x0', 'y0', 'x1', 'y1'], matches=len(hits), truncated=len(hits) > SEARCH_LIMIT,
                               rows=[[n, self.sheet(n), l['text'][:160], *box_row(l['box'])] for n, l in hits[:SEARCH_LIMIT]]), separators=(',', ':'))

    def read(self, number, bounds=None):
        if number not in self.pages:
            return f'There is no page {number}.'
        lines = sorted((l for l in self.pages[number].get('lines') or [] if not bounds or overlaps(l['box'], bounds, 0)), key=reading_key)
        if not lines:
            return f'Page {number} has no text-layer lines here; use view_pages or inspect_pdf_regions to look at it.'
        return json.dumps(dict(page=number, sheet=self.sheet(number), columns=['text', 'x0', 'y0', 'x1', 'y1'], lines=len(lines),
                               truncated=len(lines) > READ_LIMIT, rows=[[l['text'][:160], *box_row(l['box'])] for l in lines[:READ_LIMIT]]),
                          separators=(',', ':'))

    def contact_sheet(self, numbers):
        numbers = [n for n in dict.fromkeys(numbers) if n in self.pages][:12]
        if not numbers:
            return 'None of those pages exist.'
        cols = min(4, len(numbers))
        rows = math.ceil(len(numbers)/cols)
        cell_w, cell_h, label = 450, 300, 16
        with fitz.open(self.path) as source, fitz.open() as out:
            sheet = out.new_page(width=cols*cell_w, height=rows*(cell_h+label))
            for i, n in enumerate(numbers):
                r, c = divmod(i, cols)
                x, y = c*cell_w, r*(cell_h+label)
                sheet.insert_text((x+4, y+12), f'Page {n}  {self.sheet(n)}', fontsize=11)
                sheet.show_pdf_page(fitz.Rect(x+2, y+label, x+cell_w-2, y+label+cell_h-2), source, n-1)
            png = sheet.get_pixmap(alpha=False).tobytes('png')
        return [dict(type='input_text', text=f'Contact sheet of pages {numbers}, {cols} per row, in that order.'), image_content(png)]

    async def call(self, name, arguments):
        if name == 'search_text':
            return self.search(arguments['pattern'], arguments.get('pages'))
        if name == 'read_text':
            return self.read(arguments['page'], arguments.get('bounds'))
        if name == 'view_pages':
            from .pdf_worker import run_pdf
            # Send only page labels, not the accumulated document/image cache.
            reader = Reader(self.path, [dict(number=n, sheet_code=self.sheet(n)) for n in self.pages])
            return await run_pdf(reader.contact_sheet, arguments['pages'])
        if name == INSPECT['name']:
            return await self.tools.inspect(arguments, vectors=True, seen=self.seen)
        raise AgentError('Unsupported document tool')

    async def call_all(self, calls):
        """[(output, failed)] in call order. Independent calls from one turn run together; the PDF worker pool still bounds
        rendering, so a turn's close-ups no longer wait for each other."""
        async def one(name, arguments):
            try:
                return await self.call(name, json.loads(arguments) if isinstance(arguments, str) else arguments), False
            except (ValueError, KeyError, TypeError, IndexError, RuntimeError):
                return 'That request could not be served. Check the page number, bounds and arguments.', True
        return await asyncio.gather(*(one(name, arguments) for name, arguments in calls))


def overview(pages):
    """The conversation's starting point: a sheet index and every text-layer line naming a canopy-like term."""
    index = [[p['number'], p.get('sheet_code') or '', ','.join(p.get('view_kinds') or []), len(p.get('canopy_hits') or []),
              '; '.join(s['label'] for s in (p.get('scales') or [])[:3]), p.get('text_source', 'native')]
             for p in pages if not p.get('duplicate_of')]
    duplicates = [[p['number'], p['duplicate_of']] for p in pages if p.get('duplicate_of')]
    hits = [[p['number'], l['text'][:120], *box_row(l['box'])] for p in pages if not p.get('duplicate_of') for l in p.get('canopy_hits') or []]
    return json.dumps(dict(
        pages=len(pages),
        index=dict(columns=['page', 'sheet', 'view words in text', 'canopy-term lines', 'scale labels', 'text source'], rows=index),
        duplicate_pages=duplicates,
        canopy_term_lines=dict(columns=['page', 'text', 'x0', 'y0', 'x1', 'y1'], total=len(hits), rows=hits[:HIT_LIMIT])),
        separators=(',', ':'))


@dataclass(frozen=True)
class Job:
    """One conversation: the schema it returns, the role it is logged under, and its round and time limits."""
    schema: type
    role: str
    rounds: int
    deadline: int
    validate: object = None


def final_takeoff(response, schema=Takeoff):
    """The result from a response without tool calls: the last message that parses. Earlier messages may be narration."""
    texts = [''.join(part.text for part in item.content if part.type == 'output_text')
             for item in response.output if item.type == 'message']
    for text in reversed(texts):
        try:
            return schema.model_validate_json(text)
        except ValidationError:
            continue
    return None


async def converse(agents, ledger, pid, reader, prompt, opening, model, effort, job):
    ledger.event(pid, 'agent_started', dict(message=f'{job.role}: {model} · {effort}', role=job.role, model=model))
    started = time.monotonic()
    async with asyncio.timeout(job.deadline):
        if model.startswith('claude-'):
            from .claude import claude_takeoff
            return await claude_takeoff(agents, ledger, pid, reader, prompt, opening, model, effort, started, job)
        return await openai_takeoff(agents, ledger, pid, reader, prompt, opening, model, effort, started, job)


async def run_takeoff(agents, ledger, pid, path, pages, digest):
    prompt = (PROMPTS/'takeoff.md').read_text(encoding='utf-8')
    model, effort = settings.takeoff_model, settings.takeoff_effort
    vision = evidence_context(ledger, pid)
    key = hashlib.sha256(json.dumps(dict(prompt=prompt, model=model, effort=effort, schema=Takeoff.model_json_schema(), tools=TOOLS, vision=vision,
                                         version=VERSION, document_tools=DOCUMENT_TOOLS, source=digest), sort_keys=True).encode()).hexdigest()
    cached = ledger.cached(key)
    if cached:
        ledger.event(pid, 'cache', dict(message='takeoff: reused validated result', role='takeoff', model=model))
        return Takeoff.model_validate(cached)
    job = Job(Takeoff, 'takeoff', settings.takeoff_rounds, settings.takeoff_deadline)
    result = await converse(agents, ledger, pid, Reader(path, pages), prompt, 'Drawing set overview: ' + overview(pages) + vision, model, effort, job)
    ledger.cache(key, result.model_dump())
    return result


async def run_completion(agents, ledger, pid, path, pages, digest, *, schema, context,
                         role='feature_completion', validate=None):
    """Builder measurement completion uses the same source-reading conversation engine."""
    prompt = (PROMPTS/'takeoff.md').read_text(encoding='utf-8') + '\n\n' + (PROMPTS/f'{role}.md').read_text(encoding='utf-8')
    model, effort = settings.takeoff_review_model or settings.takeoff_model, settings.takeoff_review_effort
    opening = 'Drawing set overview: ' + overview(pages) + evidence_context(ledger, pid) + '\n' + json.dumps(context)
    key = hashlib.sha256(json.dumps(dict(prompt=prompt, model=model, effort=effort, schema=schema.model_json_schema(),
        tools=TOOLS, version=VERSION, document_tools=DOCUMENT_TOOLS, source=digest, opening=opening), sort_keys=True).encode()).hexdigest()
    cached = ledger.cached(key)
    if cached:
        result = schema.model_validate(cached)
        if not validate or not validate(result):
            ledger.event(pid, 'cache', dict(message=f'{role}: reused validated result', role=role, model=model))
            return result
    job = Job(schema, role, settings.takeoff_rounds, settings.takeoff_deadline, validate)
    result = await converse(agents, ledger, pid, Reader(path, pages), prompt, opening, model, effort, job)
    if not validate or not validate(result):
        ledger.cache(key, result.model_dump())
    return result


TYPE_FIELDS = KINDS + PERGOLA_KINDS + ('posts',)


def expand_repeats(takeoff):
    """Each entry with same_as gets the type values its entry left null, and the type's non-plan views, from the earlier
    entry it names, so every installation is checked and reported in full. Plan views stay the entry's own: they locate it."""
    canopies = [dict(c) for c in takeoff['canopies']]
    for number, canopy in enumerate(canopies, 1):
        source = canopy.get('same_as')
        if not source or source >= number:
            continue
        root = canopies[source-1]
        if root['product'] != canopy['product']:
            continue
        for field in TYPE_FIELDS:
            if canopy.get(field) is None and root.get(field) is not None:
                canopy[field] = copy.deepcopy(root[field])
                # A printed, schedule or level value states the type; a scaled span measures the one drawn installation.
                if field != 'posts' and root[field].get('method') == 'scaled':
                    canopy.setdefault('copied_scaled', []).append(field)
        own = {(v['page'], v['kind'], v['title']) for v in canopy['views']}
        canopy['views'] = canopy['views'] + [copy.deepcopy(v) for v in root['views']
                                             if v['kind'] != 'plan' and (v['page'], v['kind'], v['title']) not in own]
        canopy['notes'] = (canopy['notes'] + f' Type values from C-{source:02d}.').strip()
    return dict(takeoff, canopies=canopies)


def dimension_value(dim):
    try:
        return dimension_mm(dim['value']) if dim else None
    except ValueError:
        return None


def close(a, b):
    return a is not None and b is not None and abs(a-b) <= max(152.4, .05*max(a, b))


def merge_depictions(takeoff):
    """An entry seen only in sections, elevations or details is usually a plan item drawn again. It joins the one plan
    item of the same product and scope with its tag or, failing that, its depth (and width, either way round, when
    given) within max(6 in, 5%). It adds its views, and a projection, height or post count the plan item lacks; never
    its width or fascia. No match, or several, keeps it as its own entry."""
    canopies = [copy.deepcopy(c) for c in takeoff['canopies']]
    on_plan = [c for c in canopies if any(v['kind'] == 'plan' for v in c['views'])]
    merged = []
    for drawn in canopies:
        if any(drawn is c for c in on_plan) or drawn.get('portion_of'):
            continue
        # Existing work never merges into new work, or the reverse.
        peers = [c for c in on_plan if c['product'] == drawn['product'] and not c.get('portion_of')
                 and (c.get('scope') == 'existing') == (drawn.get('scope') == 'existing')]
        tag = (drawn.get('tag') or '').strip().casefold()
        matches, basis = [c for c in peers if tag and (c.get('tag') or '').strip().casefold() == tag], 'tag'
        if not matches:
            depth, width = dimension_value(drawn['projection']), dimension_value(drawn['width'])
            matches, basis = [c for c in peers if depth and (
                close(depth, dimension_value(c['projection'])) and (width is None or close(width, dimension_value(c['width'])))
                or width is not None and close(depth, dimension_value(c['width'])) and close(width, dimension_value(c['projection'])))], 'size'
        if len(matches) != 1:
            continue
        target = matches[0]
        seen = {(v['page'], v['kind'], v['title']) for v in target['views']}
        target['views'] += [v for v in drawn['views'] if (v['page'], v['kind'], v['title']) not in seen]
        for field in ('projection', 'height', 'posts'):
            if target.get(field) is None and drawn.get(field) is not None:
                target[field] = drawn[field]
        titles = '; '.join(v['title'] for v in drawn['views'])
        target['notes'] = (target['notes'] + f' Also drawn in {titles}, matched by {basis}'
                           + (' (inferred: that drawing does not name it).' if basis == 'size' else '.')).strip()
        merged.append(drawn)
    return dict(takeoff, canopies=[c for c in canopies if not any(c is m for m in merged)])


SCALED_NOTE = 'is scaled from the drawing, not printed; confirm it'


def flagged(systems):
    """Canopies the server could not accept in full: a required value missing or failing its check. A checked scaled value
    only waits for a person, so it alone does not call the backup review."""
    return [(number, system) for number, system in enumerate(systems, 1)
            if any(not issue.endswith(SCALED_NOTE) for issue in system['issues'])]


async def run_review(agents, ledger, pid, path, pages, digest, takeoff, systems):
    """Backup review: the review model gets the first pass and only the values the server could not accept, with the
    same tools, and returns fixes for those values. merge_review keeps a fix only where it passes the same checks."""
    model, effort = settings.takeoff_review_model, settings.takeoff_review_effort
    prompt = (PROMPTS/'takeoff.md').read_text(encoding='utf-8') + (PROMPTS/'takeoff_review.md').read_text(encoding='utf-8')
    first = dict(takeoff, canopies=[dict(number=n, **c) for n, c in enumerate(takeoff['canopies'], 1)])
    listing = [dict(number=n, name=s['name'], product=s['product'], location=s['location'], server_issues=s['issues'])
               for n, s in flagged(systems)]
    opening = ('Drawing set overview: ' + overview(pages) + evidence_context(ledger, pid) + '\n\nFirst-pass take-off: ' + json.dumps(first, separators=(',', ':'))
               + '\n\nCanopies to review: ' + json.dumps(listing, separators=(',', ':')))
    key = hashlib.sha256(json.dumps(dict(prompt=prompt, model=model, effort=effort, schema=TakeoffReview.model_json_schema(), tools=TOOLS,
                                         version=VERSION, document_tools=DOCUMENT_TOOLS, source=digest, opening=opening),
                                    sort_keys=True).encode()).hexdigest()
    cached = ledger.cached(key)
    if cached:
        ledger.event(pid, 'cache', dict(message='takeoff_review: reused validated result', role='takeoff_review', model=model))
        return TakeoffReview.model_validate(cached)
    job = Job(TakeoffReview, 'takeoff_review', settings.takeoff_review_rounds, settings.takeoff_review_deadline)
    result = await converse(agents, ledger, pid, Reader(path, pages), prompt, opening, model, effort, job)
    ledger.cache(key, result.model_dump())
    return result


def merge_review(takeoff, review, pages):
    """(merged take-off, accepted [(canopy number, field)], rejected [reason]). A fix replaces a value only when the
    first pass has none or its value failed a check, and the fix itself passes the same check."""
    merged = copy.deepcopy(takeoff)
    accepted, rejected = [], []
    canopies = merged['canopies']
    for fix in review['fixes']:
        where, kind = f"C-{fix['canopy']:02d} {fix['field']}", fix['field']
        if fix['dimension'] is None:
            continue
        if not 1 <= fix['canopy'] <= len(canopies):
            rejected.append(f'{where}: there is no such canopy')
            continue
        canopy = canopies[fix['canopy']-1]
        if kind in PERGOLA_KINDS and canopy['product'] != 'pergola':
            rejected.append(f'{where}: only pergolas carry {kind}')
            continue
        if canopy[kind]:
            value, problems = check_dimension(kind, canopy[kind], pages)
            if value and not problems:
                rejected.append(f'{where}: the first pass already has a confirmed value')
                continue
        value, problems = check_dimension(kind, fix['dimension'], pages)
        if not value or problems:
            rejected.append(f"{where}: {'; '.join(problems) or 'no value'}")
            continue
        canopy[kind] = fix['dimension']
        accepted.append((fix['canopy'], kind))
    for entry in review['posts']:
        where = f"C-{entry['canopy']:02d} posts"
        canopy = canopies[entry['canopy']-1] if 1 <= entry['canopy'] <= len(canopies) else None
        if not canopy or canopy['product'] != 'pergola' or canopy['posts'] is not None:
            rejected.append(f'{where}: not a pergola missing its post count')
            continue
        canopy['posts'] = entry['posts']
        accepted.append((entry['canopy'], 'posts'))
    return merged, accepted, rejected


def mark_reviewed(systems, accepted, model):
    """Record which values the backup reviewer supplied (systems are numbered as the take-off's canopies)."""
    for number, kind in accepted:
        system = systems[number-1]
        system['reviewed_by'] = model
        system.setdefault('reviewed_fields', []).append(kind)
        for m in system['measurements']:
            if m['kind'] == kind:
                m['measured_by'] = m['reviewed_by'] = model


async def openai_takeoff(agents, ledger, pid, reader, prompt, opening, model, effort, started, job):
    await agents.connect()
    history = [dict(role='system', content=prompt), dict(role='user', content=[dict(type='input_text', text=opening)])]
    corrections = 0
    for turn in range(job.rounds):
        final = turn == job.rounds-1 or time.monotonic()-started > .75*job.deadline
        if final:
            history.append(dict(role='user', content=FINAL))
        # Tools stay in every request, disabled on the final turn, so the whole conversation remains a cached prefix.
        # The output format is sent as a plain schema rather than the SDK's text_format: with text_format the SDK parses
        # every response, and a turn that narrates ("I'll trace the canopy...") beside its tool calls raised and ended the run.
        response = await agents.request(job.role, model=model, reasoning={'effort': effort}, store=False,
                                        include=['reasoning.encrypted_content'], input=history, tools=TOOLS,
                                        tool_choice='none' if final else 'auto', parallel_tool_calls=True,
                                        prompt_cache_key=f'canopy-{job.role}-{pid[:24]}', text={'format': FORMATS.get(job.schema) or type_to_text_format_param(job.schema)},
                                        max_output_tokens=64000)
        usage = response.usage.model_dump() if response.usage else {}
        ledger.event(pid, 'usage', dict(message=f'{job.role}: response received', role=job.role, model=model, response_id=response.id,
                                        usage=usage, turn=turn, elapsed_ms=round((time.monotonic()-started)*1000)))
        if response.status != 'completed':
            raise AgentError(f'{job.role}: incomplete output; no result accepted')
        calls = [item for item in response.output if item.type == 'function_call']
        if not calls:
            result = final_takeoff(response, job.schema)
            if result is not None:
                problems = job.validate(result) if job.validate else []
                if problems and not final and corrections < 2:
                    corrections += 1
                    history.extend(wire(item) for item in response.output)
                    history.append(dict(role='user', content='Correct these source-validation problems, or explicitly leave affected values unresolved. Return the full result.\n' + json.dumps(problems)))
                    continue
                return result
            if final:
                raise AgentError(f'{job.role}: refusal or missing structured result; no result accepted')
            history.extend(wire(item) for item in response.output)
            history.append(dict(role='user', content=NUDGE))
            continue
        history.extend(wire(item) for item in response.output)
        outputs = await reader.call_all([(call.name, call.arguments) for call in calls])
        for call, (output, _) in zip(calls, outputs):
            history.append(dict(type='function_call_output', call_id=call.call_id, output=output))
        ledger.event(pid, 'takeoff_tools', dict(message=f"Read {', '.join(c.name for c in calls)}", role=job.role, turn=turn))
    raise AgentError(f'{job.role}: tool budget exhausted without a result')


def overlaps(a, b, margin=.004):
    return a['x0']-margin <= b['x1'] and b['x0']-margin <= a['x1'] and a['y0']-margin <= b['y1'] and b['y0']-margin <= a['y1']


def same_row(a, b):
    """Vertical overlap of at least half the shorter line: the two texts share one table row."""
    overlap = min(a['y1'], b['y1']) - max(a['y0'], b['y0'])
    return overlap >= .5*min(a['y1']-a['y0'], b['y1']-b['y0'])


def tag_pattern(tag):
    return re.compile(rf'(?<![A-Za-z0-9-]){re.escape(tag.strip())}(?![A-Za-z0-9-])', re.I)


def lines_at(page, box, margin=.004):
    return [l for l in page.get('lines') or [] if overlaps(l['box'], box, margin)]


def dimension_line(lines, value_mm):
    """The text-layer line that prints this value as a dimension, if any."""
    for line in lines:
        for match in DIMENSION.finditer(line['text']):
            try:
                if abs(dimension_mm(match.group())-value_mm)/value_mm <= .002:
                    return line
            except ValueError:
                continue
    return None


ZERO_LEVEL = re.compile(r"0+(?:\.0+)?\s*['′’](?:\s*-?\s*0+(?:\.0+)?\s*[\"″”]?)?")


def level_mm(text):
    """A level mark's value in mm; unlike a dimension, 0'-0" is a valid level."""
    if ZERO_LEVEL.fullmatch(text.strip()):
        return 0.0
    return dimension_mm(text)


def level_at(page, citation):
    """The level the citation names, if it names exactly one and the text layer prints it at the cited place."""
    cited = [match.group() for match in DIMENSION.finditer(citation['text'])]
    if len(cited) != 1:
        return None
    try:
        wanted = level_mm(cited[0])
    except ValueError:
        return None
    for line in lines_at(page, citation['box']):
        for match in DIMENSION.finditer(line['text']):
            try:
                if abs(level_mm(match.group())-wanted) <= .5:
                    return wanted
            except ValueError:
                continue
    return None


def check_dimension(kind, dim, pages):
    """(value_mm, issues). Printed and schedule values must be printed where they are cited; a scaled value is
    recomputed from its endpoints and the view's printed scale, which must agree with a printed calibration span."""
    name = kind.capitalize()
    issues = []
    try:
        claimed = dimension_mm(dim['value'])
    except ValueError:
        return None, [f'{name} "{dim["value"]}" has no explicit feet/inches or metric units']
    page = pages.get(dim['source']['page'])
    if not page:
        return None, [f'{name} cites page {dim["source"]["page"]}, which is not in this set']
    if dim['method'] == 'levels':
        lower = dim.get('lower')
        if not lower:
            return claimed, [f'{name} from level marks needs both marks cited']
        upper, bottom = level_at(page, dim['source']), level_at(pages.get(lower['page']) or {}, lower)
        if upper is None or bottom is None:
            return claimed, [f'{name}: a cited level mark is not in the PDF text at the cited place']
        if upper <= bottom:
            return claimed, [f'{name}: the upper level mark is not above the lower one']
        if abs((upper-bottom)-claimed) > max(12.7, .005*claimed):
            issues.append(f'{name}: the reported {dim["value"]} differs from the difference between the level marks')
        return upper-bottom, issues
    if dim['method'] in ('printed', 'schedule'):
        line = dimension_line(lines_at(page, dim['source']['box']), claimed)
        if not line:
            issues.append(f'{name} {dim["value"]} is not in the PDF text at the cited place on page {page["number"]}')
        tag = dim.get('row_tag')
        if dim['method'] == 'schedule' and tag and line:
            tag_page = pages.get(tag['page']) or {}
            tags = [l for l in lines_at(tag_page, tag['box']) if tag_pattern(tag['text'].strip()).search(l['text'])] if tag['text'].strip() else []
            if not tags:
                issues.append(f'{name}: schedule tag {tag["text"]!r} is not in the PDF text at the cited place')
            elif tag['page'] != page['number'] or not any(same_row(t['box'], line['box']) for t in tags):
                # Rows often repeat a value (two types both 4'-0" deep) and the model may cite the first one it saw.
                # The value stands if the tag's own row prints it; the citation is moved to that cell.
                row = [l for l in page.get('lines') or [] if tag['page'] == page['number'] and l['box']['x0'] < tags[0]['box']['x0']+.45
                       and any(same_row(t['box'], l['box']) for t in tags)]
                own = dimension_line(row, claimed)
                if own:
                    dim['source'] = dict(dim['source'], text=own['text'], box=own['box'])
                else:
                    issues.append(f'{name} {dim["value"]} is not on the {tag["text"]} schedule row')
        return claimed, issues
    scale, points = dim.get('scale'), [dim.get(k) for k in ('start', 'end', 'calibration_start', 'calibration_end')]
    if not scale or any(p is None for p in points):
        return claimed, [f'{name} is scaled without a cited scale, calibration span and endpoints']
    if scale['page'] != page['number']:
        return claimed, [f'{name}: the scale and the calibration dimension are on different pages']
    if CALIBRATION_QUALIFIER.search(dim['source']['text']) or CALIBRATION_QUALIFIER.search(scale['text']):
        return claimed, [f'{name}: an approximate, variable or not-to-scale reference cannot calibrate a scaled measurement']
    ratio = None
    for line in lines_at(page, scale['box']):
        for label in SCALE.finditer(line['text']):
            try:
                ratio = scale_ratio(label.group())
                if ratio and CALIBRATION_QUALIFIER.search(line['text']):
                    return claimed, [f'{name}: the printed scale is marked approximate, variable or not to scale']
                break
            except ValueError:
                continue
        if ratio:
            break
    try:
        _, known = dimension_in(dim['source']['text'])
    except ValueError:
        known = None
    if not ratio:
        return claimed, [f'{name}: no usable printed scale in the PDF text at the cited place on page {page["number"]}']
    calibration = dimension_line(lines_at(page, dim['source']['box']), known) if known else None
    if not calibration:
        return claimed, [f'{name}: calibration dimension {dim["source"]["text"]!r} is not in the PDF text at the cited place']
    if CALIBRATION_QUALIFIER.search(calibration['text']):
        return claimed, [f'{name}: the printed calibration dimension is marked approximate, variable or not to scale']
    start, end, cal_start, cal_end = points
    calibrated = distance(cal_start, cal_end, page)*ratio*25.4/72
    if abs(calibrated-known)/known > .025:
        issues.append(f'{name}: the printed scale disagrees with the calibration dimension (>2.5%)')
    measured = distance(start, end, page)*ratio*25.4/72
    if measured < 1:
        return claimed, issues + [f'{name}: measured endpoints coincide']
    if abs(measured-claimed)/claimed > .025:
        issues.append(f'{name}: the reported {dim["value"]} differs from the span between its endpoints (>2.5%)')
    return measured, issues


def verified_shared_scope(citation, pages):
    if not citation or not citation['text'].strip():
        return None
    pattern = tag_pattern(citation['text'])
    for line in lines_at(pages.get(citation['page']) or {}, citation['box']):
        if pattern.search(line['text']) and (TYPICAL.search(line['text']) or QUANTITY.search(line['text'])):
            return dict(citation, text=line['text'], box=line['box'])
    return None


def systems_from(takeoff, pages, model):
    """Ledger records in the shape the UI and reports read; every value carries its check result."""
    systems = []
    for i, canopy in enumerate(takeoff['canopies'], 1):
        sid = f'C-{i:02d}'
        occurrences = [dict(observation_id=f'{sid}:v{j}', page=v['page'], sheet_code=(pages.get(v['page']) or {}).get('sheet_code'),
                            title=v['title'], kind=v['kind'], orientation='', bounds=v['box'], supporting=v['kind'] in ('section', 'detail'))
                       for j, v in enumerate(canopy['views'], 1)]
        # A box around the canopy on each plan or elevation lets users see where it is; it is not a traced outline.
        outlines = [dict(observation_id=o['observation_id'], page=o['page'], approximate=True,
                         points=[dict(x=b['x0'], y=b['y0']), dict(x=b['x1'], y=b['y0']), dict(x=b['x1'], y=b['y1']), dict(x=b['x0'], y=b['y1'])])
                    for o in occurrences for b in [o['bounds']] if o['kind'] in ('elevation', 'plan') and b['x1'] > b['x0'] and b['y1'] > b['y0']]
        dimensions, measurements, issues = {}, [], []
        pergola = canopy['product'] == 'pergola'
        for kind in KINDS + (PERGOLA_KINDS if pergola else ()):
            dim = canopy[kind]
            if not dim:
                dimensions[kind] = None
                if kind not in OPTIONAL:
                    issues.append(f'{kind.capitalize()} is unresolved')
                continue
            value, problems = check_dimension(kind, dim, pages)
            scaled = dim['method'] == 'scaled'
            page = pages.get(dim['source']['page']) or {}
            m = dict(kind=kind, segment='main', axis_role='system', observation_id=None, method=dim['method'], printed_dimension=dim['value'],
                     value_mm=round(value, 2) if value else None, value_ft=round(value/304.8, 4) if value else None,
                     page=dim['source']['page'], sheet_code=page.get('sheet_code'), view_title=f'Cited text: {dim["source"]["text"][:80]}',
                     basis=dim['basis'], citation=dim['source'], lower=dim.get('lower'), row_tag=dim.get('row_tag'),
                     start=dim['start'] if scaled else None, end=dim['end'] if scaled else None,
                     scale=dict(label=dim['scale']['text'], verification=f'Calibrated against {dim["source"]["text"]}') if scaled and dim.get('scale') else None,
                     status='measured' if value and not problems else 'unverified', issues=problems)
            if scaled and (scope := verified_shared_scope(dim.get('shared_scope'), pages)):
                m['shared_scope'] = scope
            if kind in canopy.get('copied_scaled', ()):
                problems = problems + [f'{kind.capitalize()} was scaled on another installation\'s drawing; confirm it applies here']
                m.update(status='unverified', issues=problems)
            measurements.append(m)
            dimensions[kind] = m if value else None
            issues += problems
            if scaled and value and not problems:
                # The scale check proves the arithmetic, not that the sheets give this value: a person confirms it.
                issues.append(f'{kind.capitalize()} {dim["value"]} {SCALED_NOTE}')
        if dimensions.get('fascia') and dimensions.get('width'):
            fascia = dimensions['fascia']['value_mm']
            if fascia > 914.4 or fascia/dimensions['width']['value_mm'] > .25:
                issues.append('Fascia is unusually tall; inspect deck-face boundaries')
        posts = canopy['posts'] if pergola else None
        if pergola and posts is None:
            issues.append('Post count is unresolved')
        systems.append(dict(id=sid, name=canopy['name'], location=canopy['location'], orientation='', product=canopy['product'],
                            scope=canopy.get('scope', 'unknown'), portion_of=canopy.get('portion_of'),
                            post_count=posts['count'] if posts else None, posts=posts,
                            canopy_type=canopy['canopy_type'], support=canopy['support'],
                            tag=canopy['tag'], mounting=canopy['mounting'], status='confirmed', match_basis=canopy['notes'],
                            observation_ids=[], supporting_observation_ids=[], aliases=[], occurrences=occurrences, outlines=outlines,
                            measurements=measurements, dimensions=dimensions, issues=list(dict.fromkeys(issues)),
                            review_status='ready' if not issues else 'needs_review', measured_by=model, mode='conversation'))
    return systems
