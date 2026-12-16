import asyncio
import dataclasses
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

import canopy.takeoff as takeoff
from canopy.takeoff import Reader, check_dimension, overview, run_takeoff, systems_from


def schedule_line(text, x0, y0, x1=None, h=.004):
    return dict(text=text, box=dict(x0=x0, y0=y0, x1=x1 or x0+.012, y1=y0+h))


# The A-301 ATTACHED CANOPY SCHEDULE and CANOPY NOTES as PyMuPDF indexes them (CFA Fishkill set).
PAGE = dict(number=30, sheet_code='A-301', lines=[
    schedule_line('ATTACHED CANOPY SCHEDULE SE', .612, .857, .72, .009),
    schedule_line('Overall', .659, .869), schedule_line('Overall', .675, .869), schedule_line('Width', .660, .873), schedule_line('Depth', .675, .873),
    schedule_line('Mark', .607, .874), schedule_line('Description', .624, .874), schedule_line('Count', .646, .874),
    schedule_line('C1-C', .603, .880), schedule_line('Exterior Canopy', .618, .880, .641), schedule_line('10', .651, .880),
    schedule_line('6\' - 4"', .663, .880), schedule_line('1\' - 0"', .679, .880), schedule_line('0\' - 0"', .707, .880),
    schedule_line('C3-C', .603, .886), schedule_line('Exterior Canopy', .618, .886, .641), schedule_line('1', .653, .886),
    schedule_line('15\' - 4"', .661, .886), schedule_line('2\' - 6"', .679, .886), schedule_line('0\' - 0"', .707, .886),
    schedule_line('CANOPY NOTES:', .606, .916, .632),
    schedule_line('BUILDING MOUNTED CANOPIES', .606, .926, .655), schedule_line('- 8" THICK CANOPY', .660, .926, .689),
    schedule_line('COLUMN MOUNTED CANOPIES', .606, .946, .653), schedule_line('- 10" THICK CANOPY', .660, .946, .691),
    schedule_line('C1-C', .30, .880),  # an elevation tag bubble elsewhere on the sheet, at the same height
])


def message(text):
    return SimpleNamespace(type='message', content=[SimpleNamespace(type='output_text', text=text)])


def line(text, x0, y0, x1=None, h=.004):
    return dict(text=text, box=dict(x0=x0, y0=y0, x1=x1 or x0+.03, y1=y0+h))


def cite(text, page, l):
    return dict(page=page, text=text, box=l['box'])


SCALED_PAGE = dict(number=5, sheet_code='A-201', width_pt=720, height_pt=720, lines=[
    line('1/4" = 1\'-0"', .10, .80, .18), line('10\'-0"', .20, .52), line('SOUTH ELEVATION', .10, .76, .25)])
PAGES = {30: dict(PAGE, width_pt=720, height_pt=720), 5: SCALED_PAGE}


def dim(value, method, source, **extra):
    d = dict(value=value, method=method, source=source, lower=None, row_tag=None, scale=None, start=None, end=None,
             calibration_start=None, calibration_end=None, basis='test')
    d.update(extra)
    return d


def row_line(text, y):
    return next(l for l in PAGE['lines'] if l['text'] == text and abs(l['box']['y0']-y) < 1e-6)


def test_schedule_value_must_be_printed_on_the_tags_row():
    width = row_line('6\' - 4"', .880)
    tag = next(l for l in PAGE['lines'] if l['text'] == 'C1-C' and l['box']['x0'] == .603)  # the schedule's Mark cell
    value, issues = check_dimension('width', dim('6\'-4"', 'schedule', cite('6\' - 4"', 30, width), row_tag=cite('C1-C', 30, tag)), PAGES)
    assert value == pytest.approx(1930.4) and issues == []
    # C3-C's width is printed, but not on the C1-C row.
    other = row_line('15\' - 4"', .886)
    _, issues = check_dimension('width', dim('15\'-4"', 'schedule', cite('15\' - 4"', 30, other), row_tag=cite('C1-C', 30, tag)), PAGES)
    assert issues == ['Width 15\'-4" is not on the C1-C schedule row']


def test_a_repeated_schedule_value_cited_from_another_row_moves_to_the_tags_row():
    # CFA schedules give C4-B and C4-L the same 4'-0" depth; Astra cited the C4-B cell for C4-L on two sets.
    page = dict(number=7, width_pt=720, height_pt=720, lines=[
        line('C4-B', .60, .50), line('5\' - 4"', .66, .50), line('4\' - 0"', .68, .50),
        line('C4-L', .60, .51), line('28\' - 4"', .66, .51), line('4\' - 0"', .68, .51)])
    c4b_depth, c4l_tag, c4l_depth = page['lines'][2], page['lines'][3], page['lines'][5]
    d = dim('4\'-0"', 'schedule', cite('4\' - 0"', 7, c4b_depth), row_tag=cite('C4-L', 7, c4l_tag))
    value, issues = check_dimension('projection', d, {7: page})
    assert value == pytest.approx(1219.2) and issues == [] and d['source']['box'] == c4l_depth['box']
    # A value the tag's row does not print is still flagged.
    d = dim('5\'-4"', 'schedule', cite('5\' - 4"', 7, page['lines'][1]), row_tag=cite('C4-L', 7, c4l_tag))
    assert check_dimension('width', d, {7: page})[1] == ['Width 5\'-4" is not on the C4-L schedule row']


def test_printed_value_must_be_in_the_text_at_the_cited_place():
    note = next(l for l in PAGE['lines'] if l['text'] == '- 8" THICK CANOPY')
    value, issues = check_dimension('fascia', dim('0\'-8"', 'printed', cite('8"', 30, note)), PAGES)
    assert value == pytest.approx(203.2) and issues == []
    _, issues = check_dimension('fascia', dim('0\'-9"', 'printed', cite('9"', 30, note)), PAGES)
    assert 'not in the PDF text at the cited place' in issues[0]


def test_scaled_value_is_recomputed_from_endpoints_and_a_checked_scale():
    scale, calibration = SCALED_PAGE['lines'][0], SCALED_PAGE['lines'][1]
    # 1/4" = 1'-0": 10'-0" is 180 pt (0.25 of a 720 pt page); 6'-4" is 114 pt.
    good = dim('6\'-4"', 'scaled', cite('10\'-0"', 5, calibration), scale=cite('1/4" = 1\'-0"', 5, scale),
               calibration_start=dict(x=.1, y=.5), calibration_end=dict(x=.35, y=.5), start=dict(x=.4, y=.3), end=dict(x=.4+114/720, y=.3))
    value, issues = check_dimension('width', good, PAGES)
    assert value == pytest.approx(1930.4, rel=1e-4) and issues == []
    wrong = dict(good, value='7\'-0"', calibration_end=dict(x=.3, y=.5))
    value, issues = check_dimension('width', wrong, PAGES)
    assert value == pytest.approx(1930.4, rel=1e-4)  # the server's number, not the reported one
    assert any('disagrees with the calibration' in i for i in issues) and any('differs from the span' in i for i in issues)
    _, issues = check_dimension('width', dict(good, scale=None), PAGES)
    assert 'without a cited scale' in issues[0]


def test_records_keep_every_value_with_its_check_and_mark_gaps():
    width = row_line('6\' - 4"', .880)
    canopy = dict(name='Dining window canopy', tag='C1-C', location='South face, window 3', mounting='building-mounted', product='canopy', canopy_type='hanger_rod', support='hanger rods',
                  views=[dict(page=30, kind='elevation', title='South elevation', box=dict(x0=.2, y0=.3, x1=.4, y1=.35))],
                  width=dim('6\'-4"', 'printed', cite('6\' - 4"', 30, width)), projection=None,
                  fascia=dim('0\'-9"', 'printed', cite('9"', 30, width)), notes='Tag C1-C on A-301')
    system, = systems_from(dict(canopies=[canopy], excluded=[], warnings=[]), PAGES, 'gpt-6-astra')
    assert system['id'] == 'C-01' and system['dimensions']['width']['value_mm'] == pytest.approx(1930.4)
    assert system['dimensions']['width']['status'] == 'measured' and system['dimensions']['projection'] is None
    assert system['measurements'][1]['status'] == 'unverified' and system['review_status'] == 'needs_review'
    assert 'Projection is unresolved' in system['issues'] and system['outlines'][0]['approximate']


def test_tools_read_the_text_layer_and_render_contact_sheets(tmp_path):
    from scripts.create_demo import create
    from canopy.pdf import index_pdf
    path = create(tmp_path/'source.pdf')
    pages = index_pdf(path)
    reader = Reader(path, pages)
    found = json.loads(reader.search('canopy', None))
    assert found['matches'] >= 1 and found['rows'][0][0] in {p['number'] for p in pages}
    assert json.loads(reader.read(1, None))['page'] == 1 and 'no page 99' in reader.read(99, None)
    assert reader.search('(', None).startswith('Invalid regular expression')
    sheet = reader.contact_sheet([1, 2, 2, 99])
    assert 'pages [1, 2]' in sheet[0]['text'] and sheet[1]['image_url'].startswith('data:image/png;base64,')
    assert json.loads(overview(pages))['pages'] == len(pages)


class FakeLedger:
    def project(self, pid): return {}
    def __init__(self):
        self.events, self.store = [], {}

    def event(self, pid, kind, body):
        self.events.append((kind, body))

    def cached(self, key):
        return self.store.get(key)

    def cache(self, key, value):
        self.store[key] = value


def test_one_conversation_uses_tools_then_returns_the_take_off(tmp_path, monkeypatch):
    from scripts.create_demo import create
    from canopy.pdf import index_pdf
    from canopy.schemas import Takeoff
    path = create(tmp_path/'source.pdf')
    pages = index_pdf(path)
    final = Takeoff.model_validate(dict(canopies=[], excluded=[dict(description='Roof overhang', reason='Part of the building')], warnings=[]))
    requests = []

    class FakeAgents:
        async def connect(self):
            return None

        async def request(self, role, **params):
            requests.append(deepcopy({k: v for k, v in params.items() if k != 'input'}) | dict(history=len(params['input'])))
            if len(requests) == 1:
                call = SimpleNamespace(type='function_call', name='search_text', call_id='c1', arguments=json.dumps(dict(pattern='canopy', pages=None)))
                # Narration beside tool calls once ended a whole run when the SDK parsed every response.
                return SimpleNamespace(id='r1', status='completed', usage=None, output=[message("I'll trace the canopy first."), call])
            if len(requests) == 2:
                return SimpleNamespace(id='r2', status='completed', usage=None, output=[message('Checking one more sheet.')])
            return SimpleNamespace(id='r3', status='completed', usage=None, output=[message('Here is the take-off.'), message(final.model_dump_json())])

    monkeypatch.setattr(takeoff, 'settings', dataclasses.replace(takeoff.settings, takeoff_rounds=4))
    ledger = FakeLedger()
    result = asyncio.run(run_takeoff(FakeAgents(), ledger, 'p'*32, path, pages, 'digest'))
    assert result.excluded[0].reason == 'Part of the building'
    assert [r['tool_choice'] for r in requests] == ['auto']*3 and all(len(r['tools']) == 4 for r in requests)
    assert requests[1]['history'] == requests[0]['history'] + 3  # narration, the call and its output
    assert requests[2]['history'] == requests[1]['history'] + 2  # a reply with neither tools nor a take-off gets a nudge
    assert len({r['prompt_cache_key'] for r in requests}) == 1
    assert all(r['text']['format']['name'] == 'Takeoff' and 'text_format' not in r for r in requests)
    # A rerun of the same document reuses the validated result.
    again = asyncio.run(run_takeoff(FakeAgents(), ledger, 'p'*32, path, pages, 'digest'))
    assert again == result and len(requests) == 3


def test_the_take_off_writes_checked_canopies_to_the_ledger(tmp_path, monkeypatch):
    import canopy.pipeline as pipeline_module
    from canopy.pipeline import Pipeline
    from canopy.schemas import Takeoff
    from test_pipeline import setup
    db, pid = setup(tmp_path)
    page = db.rows('pages', pid)[0]
    page['lines'] = page['lines'] + [line('19\'-0"', .30, .42)]
    db.put('pages', pid, page['number'], page)
    width = dim('19\'-0"', 'printed', dict(page=page['number'], text='19\'-0"', box=dict(x0=.30, y0=.42, x1=.33, y1=.424)))
    canopy = dict(name='Loading canopy', tag=None, location='South face, door 110', mounting='building-mounted', product='canopy', canopy_type='hanger_rod', support='hanger rods',
                  views=[dict(page=page['number'], kind='plan', title='Roof plan', box=dict(x0=.28, y0=.4, x1=.5, y1=.45))],
                  width=width, projection=None, fascia=None, height=None, posts=None, spacing=None, notes='')
    result = Takeoff.model_validate(dict(canopies=[canopy], excluded=[], warnings=['Sheet A302 is referenced but not included']))

    class FakeAgents:
        async def connect(self): return None
        async def close(self): pass
        async def request(self, role, **params):
            return SimpleNamespace(id='r', status='completed', usage=None, output=[message(result.model_dump_json())])

    conversation = dataclasses.replace(pipeline_module.settings, takeoff_review_model='')  # review: test_review.py
    monkeypatch.setattr(pipeline_module, 'settings', conversation)
    monkeypatch.setattr(takeoff, 'settings', conversation)
    asyncio.run(Pipeline(db, pid, FakeAgents()).run())
    system, = db.rows('systems', pid)
    assert system['mode'] == 'conversation' and system['dimensions']['width']['value_mm'] == pytest.approx(5791.2)
    assert db.project(pid)['status'] == 'complete' and db.project(pid)['takeoff_warnings'] == ['Sheet A302 is referenced but not included']
    assert not db.rows('evidence', pid)  # the take-off records canopies, not page observations


LEVELS = dict(number=9, width_pt=720, height_pt=720, lines=[
    line('B/ BEAM 10\' - 6"', .70, .30, .80), line('T/ DECK 0\' - 0"', .70, .60, .80), line('T/ PARAPET 14\' - 0"', .70, .20, .82)])


def test_pergola_height_from_two_printed_level_marks():
    beam, deck = LEVELS['lines'][0], LEVELS['lines'][1]
    good = dim('10\'-6"', 'levels', cite('B/ BEAM 10\' - 6"', 9, beam), lower=cite('T/ DECK 0\' - 0"', 9, deck))
    value, issues = check_dimension('height', good, {9: LEVELS})
    assert value == pytest.approx(3200.4) and issues == []
    _, issues = check_dimension('height', dict(good, value='11\'-0"'), {9: LEVELS})
    assert 'differs from the difference between the level marks' in issues[0]
    # Marks swapped: the "upper" mark is the deck.
    swapped = dict(good, source=cite('T/ DECK 0\' - 0"', 9, deck), lower=cite('B/ BEAM 10\' - 6"', 9, beam))
    assert 'not above the lower one' in check_dimension('height', swapped, {9: LEVELS})[1][0]
    assert 'needs both marks' in check_dimension('height', dict(good, lower=None), {9: LEVELS})[1][0]
    # A mark the text layer does not print at the cited place.
    elsewhere = dict(good, source=cite('B/ BEAM 10\' - 6"', 9, deck))
    assert 'not in the PDF text' in check_dimension('height', elsewhere, {9: LEVELS})[1][0]


def pergola(**overrides):
    beam, deck = LEVELS['lines'][0], LEVELS['lines'][1]
    width, depth, header = line('27\'-0"', .30, .40), line('15\'-4"', .36, .45), line('2\'-0"', .45, .40)
    page = dict(LEVELS, lines=LEVELS['lines'] + [width, depth, header])
    p = dict(name='Terrace trellis', product='pergola', canopy_type='post_supported', tag=None, location='Level 1 southwest',
             mounting='column-mounted', support='steel posts',
             views=[dict(page=9, kind='plan', title='Level 1 plan', box=dict(x0=.2, y0=.3, x1=.6, y1=.5))],
             width=dim('27\'-0"', 'printed', cite('27\'-0"', 9, width)),
             projection=dim('15\'-4"', 'printed', cite('15\'-4"', 9, depth)),
             fascia=dim('2\'-0"', 'printed', cite('2\'-0"', 9, header)),
             height=dim('10\'-6"', 'levels', cite('B/ BEAM 10\' - 6"', 9, beam), lower=cite('T/ DECK 0\' - 0"', 9, deck)),
             posts=dict(count=6, page=9, box=dict(x0=.2, y0=.3, x1=.6, y1=.5), basis='Six HSS posts on the Level 1 plan'),
             spacing=None, notes='')
    p.update(overrides)
    return p, {9: page}


def test_pergola_records_carry_height_and_posts_and_spacing_is_optional():
    p, pages = pergola()
    system, = systems_from(dict(canopies=[p], excluded=[], warnings=[]), pages, 'gpt-6-astra')
    assert system['dimensions']['height']['value_mm'] == pytest.approx(3200.4) and system['dimensions']['height']['method'] == 'levels'
    assert system['post_count'] == 6 and system['dimensions']['spacing'] is None
    assert system['issues'] == [] and system['review_status'] == 'ready'
    p, pages = pergola(height=None, posts=None)
    system, = systems_from(dict(canopies=[p], excluded=[], warnings=[]), pages, 'gpt-6-astra')
    assert {'Height is unresolved', 'Post count is unresolved'} <= set(system['issues'])
    # A canopy carries none of the pergola fields and is not held back for lacking them.
    c, pages = pergola(product='canopy', height=None, posts=None)
    system, = systems_from(dict(canopies=[c], excluded=[], warnings=[]), pages, 'gpt-6-astra')
    assert 'height' not in system['dimensions'] and system['post_count'] is None
    assert not any('Height' in i or 'Post' in i for i in system['issues'])


def test_a_repeated_installation_takes_its_types_values_and_keeps_its_own_location():
    first, pages = pergola(views=[dict(page=9, kind='plan', title='Level 1 plan, bay 1', box=dict(x0=.2, y0=.3, x1=.4, y1=.5)),
                                  dict(page=9, kind='elevation', title='Typical bay', box=dict(x0=.6, y0=.1, x1=.9, y1=.4))])
    blank = dict(width=None, projection=None, fascia=None, height=None, posts=None, spacing=None, notes='')
    own_plan = dict(page=9, kind='plan', title='Level 1 plan, bay 2', box=dict(x0=.4, y0=.3, x1=.6, y1=.5))
    second = dict(first, **blank, name='Bay 2', views=[own_plan], same_as=1)
    # A reference to itself or a later entry, or to another product, is not a repeat; it keeps its own (missing) values.
    forward = dict(first, **blank, name='Bay 0', views=[own_plan], same_as=4)
    canopy = dict(first, **blank, name='Canopy', product='canopy', views=[own_plan], same_as=1)
    expanded = takeoff.expand_repeats(dict(canopies=[first, second, forward, canopy], excluded=[], warnings=[]))
    one, two, three, four = systems_from(expanded, pages, 'gpt-6.1-sol')
    assert two['dimensions']['width']['value_mm'] == pytest.approx(8229.6) and two['post_count'] == 6
    assert two['issues'] == [] and two['review_status'] == 'ready'
    assert [(o['kind'], o['title']) for o in two['occurrences']] == [('plan', 'Level 1 plan, bay 2'), ('elevation', 'Typical bay')]
    assert 'Width is unresolved' in three['issues'] and 'Width is unresolved' in four['issues']
    assert first['width'] is not None and second['width'] is None  # the model's own result is left unchanged
    # A span scaled on the first installation's drawing is copied but not confirmed for the second.
    scaled = dict(first['width'], method='scaled')
    expanded = takeoff.expand_repeats(dict(canopies=[dict(first, width=scaled), second], excluded=[], warnings=[]))
    copy = systems_from(expanded, pages, 'gpt-6.1-sol')[1]
    assert copy['review_status'] == 'needs_review' and any('another installation' in i for i in copy['issues'])
    assert copy['dimensions']['projection']['status'] == 'measured'

def test_a_canopy_drawn_only_in_a_section_joins_the_one_plan_canopy_it_shows():
    def item(name, depth, width=None, kind='plan', tag=None, scope='proposed', fascia=None):
        source = dict(page=9, text=depth, box=dict(x0=.1, y0=.1, x1=.2, y1=.2))
        return dict(name=name, product='canopy', scope=scope, canopy_type='unknown', tag=tag, location='', mounting='building-mounted',
                    support='', views=[dict(page=9, kind=kind, title=name, box=dict(x0=.1, y0=.1, x1=.2, y1=.2))],
                    width=dim(width, 'printed', source) if width else None, projection=dim(depth, 'printed', source),
                    fascia=dim(fascia, 'printed', source) if fascia else None, height=None, posts=None, spacing=None, notes='')
    big, small = item('CPY-1', '10\'-0"', '10\'-6"', tag='CPY-1'), item('CPY-2', '2\'-0"', '3\'-4"', tag='CPY-2')
    # 9'-8" is within 6 in of 10'-0"; the section's 3'-6" box depth is not the plan canopy's fascia.
    section = item('Wall section C canopy', '9\'-8"', kind='section', fascia='3\'-6"')
    merged = takeoff.merge_depictions(dict(canopies=[big, small, section], excluded=[], warnings=[]))['canopies']
    assert [c['name'] for c in merged] == ['CPY-1', 'CPY-2']
    assert [v['kind'] for v in merged[0]['views']] == ['plan', 'section'] and merged[0]['fascia'] is None
    assert 'matched by size (inferred' in merged[0]['notes'] and big['views'][1:] == []  # the input is left unchanged
    # Two plan canopies of that depth, existing work, or a depth far from every plan canopy: it stays its own entry.
    twin = item('CPY-3', '10\'-0"', '6\'-0"')
    for canopies in ([big, twin, section], [big, dict(section, scope='existing')], [small, section]):
        assert len(takeoff.merge_depictions(dict(canopies=canopies, excluded=[], warnings=[]))['canopies']) == len(canopies)
    # Its own tag beats size.
    tagged = dict(section, tag='cpy-2')
    merged = takeoff.merge_depictions(dict(canopies=[big, small, tagged], excluded=[], warnings=[]))['canopies']
    assert len(merged) == 2 and 'matched by tag.' in merged[1]['notes']
    # A portion of a connected installation is its own item, even when its depth matches a plan canopy.
    portion = dict(section, portion_of='Alternate walkway')
    assert len(takeoff.merge_depictions(dict(canopies=[big, small, portion], excluded=[], warnings=[]))['canopies']) == 3


def scaled_width(calibration):
    scale = SCALED_PAGE['lines'][0]
    return dim('6\'-4"', 'scaled', cite(calibration['text'], 5, calibration), scale=cite(scale['text'], 5, scale),
               calibration_start=dict(x=.1, y=.5), calibration_end=dict(x=.35, y=.5),
               start=dict(x=.4, y=.3), end=dict(x=.4+114/720, y=.3))


@pytest.mark.parametrize('qualifier', ['APPROX', '± 1"', 'VARIES', 'NTS', 'N.T.S.'])
def test_inexact_calibration_is_rejected_in_both_the_citation_and_original_label(qualifier):
    unlabeled = SCALED_PAGE['lines'][1]
    labeled = dict(unlabeled, text=f"{unlabeled['text']} {qualifier}")
    pages = {5: dict(SCALED_PAGE, lines=[SCALED_PAGE['lines'][0], labeled])}
    _, issues = check_dimension('width', scaled_width(labeled), pages)
    assert 'cannot calibrate' in issues[0]
    _, issues = check_dimension('width', scaled_width(unlabeled), pages)
    assert 'printed calibration dimension is marked' in issues[0]


def test_shared_endpoints_warn_without_changing_readiness_or_confirmation():
    from copy import deepcopy
    from canopy.scaled_evidence import measurements_with_warnings, shared_span_warnings
    from canopy.measurement_confirmation import evidence_key

    shared_note = line('TYP. FOR THESE TWO CANOPIES', .8, .8)
    page = dict(SCALED_PAGE, lines=[*SCALED_PAGE['lines'], shared_note])
    first, pages = pergola(product='canopy', height=None, posts=None)
    first['projection'] = scaled_width(page['lines'][1])
    second = deepcopy(first)
    second['name'] = 'Second canopy'
    second['projection']['start'], second['projection']['end'] = second['projection']['end'], second['projection']['start']
    pages[5] = page
    takeoff = dict(canopies=[first, second])
    systems = systems_from(takeoff, pages, 'gpt-6.1-sol')
    before = [evidence_key(s) for s in systems]
    warnings = shared_span_warnings(systems)
    for system in systems:
        flagged = next(m for m in measurements_with_warnings(system, warnings) if m['kind'] == 'projection')
        assert flagged['warnings'][0]['code'] == 'shared_scaled_span'
        assert flagged['warnings'][0]['system_count'] == 2
        assert flagged['status'] == 'measured' and flagged['issues'] == []
        # A scaled value is checked but not printed, so a person confirms it; the shared-span warning adds no issue.
        assert system['issues'] == ['Projection 6\'-4" is scaled from the drawing, not printed; confirm it']
        assert system['review_status'] == 'needs_review'
    from canopy.takeoff import flagged
    assert flagged(systems) == []  # the backup review cannot settle it, so it is not called
    assert [evidence_key(s) for s in systems] == before

    first['projection']['shared_scope'] = cite(shared_note['text'], 5, shared_note)
    # Only the first system has real evidence; a fabricated or missing citation cannot suppress the alert.
    second['projection']['shared_scope'] = cite('TYP. FOR ALL CANOPIES', 5, shared_note)
    assert shared_span_warnings(systems_from(takeoff, pages, 'gpt-6.1-sol'))
    second['projection']['shared_scope'] = first['projection']['shared_scope']
    assert not shared_span_warnings(systems_from(takeoff, pages, 'gpt-6.1-sol'))


@pytest.mark.parametrize('text', ['75.5 in', '6 feet 3 1/2 inches', '6\'-3 1/2"'])
def test_equivalent_explicit_units_pass_the_pdf_citation_check(text):
    printed = line(text, .2, .3)
    pages = {5: dict(SCALED_PAGE, lines=[printed])}
    value, issues = check_dimension('width', dim('75.5 in', 'printed', cite(text, 5, printed)), pages)
    assert value == pytest.approx(1917.7)
    assert issues == []
    _, issues = check_dimension('width', dim('76 in', 'printed', cite(text, 5, printed)), pages)
    assert issues
