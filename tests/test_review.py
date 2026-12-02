"""The backup review: Sol does the take-off; Astra works only on values the server could not accept."""
import asyncio
import dataclasses
import json
from types import SimpleNamespace

import pytest

import canopy.pipeline as pipeline_module
import canopy.takeoff as takeoff
from canopy.agents import AgentError
from canopy.takeoff import mark_reviewed, merge_review, systems_from
from test_takeoff import cite, dim, line, message, pergola


def lines_of(pages, text):
    return next(l for l in pages[9]['lines'] if l['text'] == text)


def test_review_fills_missing_and_failed_values_but_never_replaces_a_confirmed_one():
    # First pass: width confirmed, projection missing, fascia cited where the PDF does not print it.
    p, pages = pergola(projection=None, fascia=dim('2\'-0"', 'printed', cite('2\'-0"', 9, line('2\'-0"', .90, .90))))
    first = dict(canopies=[p], excluded=[], warnings=[])
    before, = systems_from(first, pages, 'gpt-6.1-sol')
    assert {'Projection is unresolved'} <= set(before['issues']) and any('Fascia' in i for i in before['issues'])
    depth, header = lines_of(pages, '15\'-4"'), lines_of(pages, '2\'-0"')
    posts = dict(count=9, page=9, box=dict(x0=.2, y0=.3, x1=.6, y1=.5), basis='recount')
    review = dict(fixes=[
        dict(canopy=1, field='width', dimension=dim('15\'-4"', 'printed', cite('15\'-4"', 9, depth)), note='a different reading'),
        dict(canopy=1, field='projection', dimension=dim('15\'-4"', 'printed', cite('15\'-4"', 9, depth)), note=''),
        dict(canopy=1, field='fascia', dimension=dim('2\'-0"', 'printed', cite('2\'-0"', 9, header)), note=''),
        dict(canopy=1, field='spacing', dimension=dim('1\'-6"', 'printed', cite('1\'-6"', 9, header)), note='not printed there'),
        dict(canopy=2, field='width', dimension=dim('15\'-4"', 'printed', cite('15\'-4"', 9, depth)), note=''),
        dict(canopy=1, field='height', dimension=None, note='not given')],
        posts=[dict(canopy=1, posts=posts)], notes=[])
    merged, accepted, rejected = merge_review(first, review, pages)
    assert accepted == [(1, 'projection'), (1, 'fascia')]
    assert any('already has a confirmed value' in r for r in rejected)       # width stays the first pass's
    assert any(r.startswith('C-01 spacing') for r in rejected)               # a fix that fails its check is dropped
    assert any('no such canopy' in r for r in rejected) and any('post count' in r for r in rejected)
    assert merged['canopies'][0]['width']['value'] == '27\'-0"' and first['canopies'][0]['projection'] is None  # input untouched
    after, = systems_from(merged, pages, 'gpt-6.1-sol')
    mark_reviewed([after], accepted, 'gpt-6-astra')
    assert after['review_status'] == 'ready' and after['reviewed_by'] == 'gpt-6-astra'
    by = {m['kind']: m.get('measured_by') for m in after['measurements']}
    assert by['projection'] == by['fascia'] == 'gpt-6-astra' and by['width'] is None


def test_a_canopy_cannot_gain_pergola_fields_from_the_review():
    p, pages = pergola(product='canopy', height=None, posts=None, projection=None)
    review = dict(fixes=[dict(canopy=1, field='height', dimension=p['width'], note='')],
                  posts=[dict(canopy=1, posts=dict(count=2, page=9, box=dict(x0=0, y0=0, x1=1, y1=1), basis=''))], notes=[])
    merged, accepted, rejected = merge_review(dict(canopies=[p], excluded=[], warnings=[]), review, pages)
    assert accepted == [] and len(rejected) == 2 and merged['canopies'][0]['height'] is None


def conversation(tmp_path, monkeypatch, replies, review_model='gpt-6-astra'):
    """Run the take-off on the demo fixture with scripted replies per role; returns (db, pid, roles requested)."""
    from test_pipeline import setup
    from canopy.pipeline import Pipeline
    db, pid = setup(tmp_path)
    page = db.rows('pages', pid)[0]
    page['lines'] = page['lines'] + [line('19\'-0"', .30, .42), line('4\'-0"', .40, .42), line('0\'-8"', .45, .42)]
    db.put('pages', pid, page['number'], page)
    roles = []

    class FakeAgents:
        async def connect(self): return None
        async def close(self): pass
        async def request(self, role, **params):
            roles.append(role)
            reply = replies[role](page)
            if isinstance(reply, Exception):
                raise reply
            return SimpleNamespace(id='r', status='completed', usage=None, output=[message(json.dumps(reply))])

    conversation = dataclasses.replace(pipeline_module.settings, takeoff_model='gpt-6.1-sol',
                                       takeoff_review_model=review_model, takeoff_review_rounds=2)
    monkeypatch.setattr(pipeline_module, 'settings', conversation)
    monkeypatch.setattr(takeoff, 'settings', conversation)
    asyncio.run(Pipeline(db, pid, FakeAgents()).run())
    return db, pid, roles


def first_pass(page, projection=False):
    at = lambda text, x0: dict(page=page['number'], text=text, box=line(text, x0, .42)['box'])
    canopy = dict(name='Loading canopy', tag=None, location='South face, door 110', mounting='building-mounted', product='canopy',
                  canopy_type='hanger_rod', support='hanger rods',
                  views=[dict(page=page['number'], kind='plan', title='Roof plan', box=dict(x0=.28, y0=.4, x1=.5, y1=.45))],
                  width=dim('19\'-0"', 'printed', at('19\'-0"', .30)), projection=dim('4\'-0"', 'printed', at('4\'-0"', .40)) if projection else None,
                  fascia=dim('0\'-8"', 'printed', at('0\'-8"', .45)), height=None, posts=None, spacing=None, notes='')
    return dict(canopies=[canopy], excluded=[], warnings=[])


def test_the_reviewer_runs_only_when_the_first_pass_leaves_values_open(tmp_path, monkeypatch):
    fix = lambda page: dict(fixes=[dict(canopy=1, field='projection', note='from the roof plan',
                                        dimension=dim('4\'-0"', 'printed', dict(page=page['number'], text='4\'-0"', box=line('4\'-0"', .40, .42)['box'])))],
                            posts=[], notes=['Projection found on the roof plan'])
    db, pid, roles = conversation(tmp_path, monkeypatch, dict(takeoff=first_pass, takeoff_review=fix))
    assert roles == ['takeoff', 'takeoff_review']
    system, = db.rows('systems', pid)
    assert system['review_status'] == 'ready' and system['reviewed_by'] == 'gpt-6-astra' and system['measured_by'] == 'gpt-6.1-sol'
    assert system['dimensions']['projection']['measured_by'] == 'gpt-6-astra'
    event, = [e for e in db.events(pid) if e['kind'] == 'takeoff_review']
    assert event['accepted'] == [[1, 'projection']] and event['reviewed'] == [1] and event['notes'] == ['Projection found on the roof plan']
    assert db.project(pid)['status'] == 'complete'
    # Everything confirmed on the first pass: no review request at all.
    db, pid, roles = conversation(tmp_path/'again', monkeypatch, dict(takeoff=lambda page: first_pass(page, projection=True)))
    assert roles == ['takeoff'] and db.rows('systems', pid)[0]['review_status'] == 'ready'


def test_a_failed_review_keeps_the_first_pass_and_says_so(tmp_path, monkeypatch):
    db, pid, roles = conversation(tmp_path, monkeypatch, dict(takeoff=first_pass, takeoff_review=lambda page: AgentError('takeoff_review: incomplete output')))
    system, = db.rows('systems', pid)
    assert roles == ['takeoff', 'takeoff_review'] and system['dimensions']['projection'] is None and 'reviewed_by' not in system
    project = db.project(pid)
    assert project['status'] == 'complete' and any('review did not finish' in w for w in project['takeoff_warnings'])
    # With the reviewer turned off, open values simply go to human review.
    db, pid, roles = conversation(tmp_path/'off', monkeypatch, dict(takeoff=first_pass), review_model='')
    assert roles == ['takeoff'] and db.rows('systems', pid)[0]['review_status'] == 'needs_review'


def test_sol_is_the_default_and_astra_the_backup_reviewer():
    import os, subprocess, sys
    env = {k: v for k, v in os.environ.items() if not k.startswith(('CANOPY_TAKEOFF', 'CANOPY_QUESTION'))}
    code = 'import canopy.config as c; s = c.settings; print(s.takeoff_model, s.takeoff_effort, s.takeoff_review_model, s.question_model)'
    out = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True, check=True)
    assert out.stdout.split() == ['gpt-6.1-sol', 'xhigh', 'gpt-6-astra', 'gpt-6-luna']
