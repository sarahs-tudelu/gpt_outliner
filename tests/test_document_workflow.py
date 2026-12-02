"""Region reading for inspect_pdf_regions, the single-request path that answers drawing questions, and safe errors."""
import asyncio
import dataclasses
from types import SimpleNamespace

import fitz
import pytest

from canopy.agents import Agents, AgentError, wire
from canopy.document_geometry import read_region
from canopy.questions import DrawingAnswer
from test_pipeline import setup


def test_rotated_vectors_preserve_axis_aligned_edges_and_text(tmp_path):
    path = tmp_path / 'rotated.pdf'
    with fitz.open() as doc:
        p = doc.new_page(width=400, height=600)
        p.draw_line((100, 200), (300, 200))
        p.insert_text((100, 190), 'CANOPY')
        p.set_rotation(90)
        doc.save(path)
    row = read_region(path, 1, dict(x0=.6, y0=.2, x1=.8, y1=.8))
    assert (row['width_pt'], row['height_pt']) == (600, 400)
    assert len(row['segments']) == 1
    assert row['segments'][0]['start'] == pytest.approx([2/3, .25], abs=1e-6)
    assert row['segments'][0]['end'] == pytest.approx([2/3, .75], abs=1e-6)
    assert row['text'][0]['text'] == 'CANOPY'
    for bounds in [dict(x0=0,y0=0,x1=float('nan'),y1=1), dict(x0=.8,y0=0,x1=.2,y1=1)]:
        with pytest.raises(ValueError): read_region(path, 1, bounds)
    assert read_region(path, 1, dict(x0=0,y0=0,x1=1,y1=1), 0)['omitted_segments'] == 1


def answer(text='Two canopies'):
    return DrawingAnswer(answer=text, citations=[], unresolved=[])


def test_questions_use_the_question_model_without_tools_and_cache_only_successes(tmp_path, monkeypatch):
    import canopy.agents as agents_module
    monkeypatch.setattr(agents_module, 'settings', dataclasses.replace(agents_module.settings, question_model='q-model', question_effort='low'))
    db, pid = setup(tmp_path)
    agent = Agents(db, pid)
    calls = []
    async def parse(**kw):
        calls.append(kw)
        return SimpleNamespace(status='completed', id='r', usage=None, output=[], output_parsed=answer())
    agent.client = SimpleNamespace(responses=SimpleNamespace(parse=parse))
    image = [dict(type='input_text', text='Full displayed page 1'), dict(type='input_image', image_url='data:image/png;base64,AA', detail='high')]
    result = asyncio.run(agent.call('question', DrawingAnswer, dict(question='How many canopies?'), image))
    sent, = calls
    assert result.answer == 'Two canopies'
    assert sent['model'] == 'q-model' and sent['reasoning'] == {'effort': 'low'} and sent['tools'] == [] and sent['text_format'] is DrawingAnswer
    assert 'One system ID identifies one physical canopy' in sent['input'][0]['content']  # prompts/question.md
    assert sent['input'][1]['content'][:2] == image  # page images lead, so questions about the same sheets share a cached prefix
    asyncio.run(agent.call('question', DrawingAnswer, dict(question='How many canopies?'), image))
    assert len(calls) == 1, 'the same question about the same sheets reuses the validated answer'
    async def incomplete(**kw):
        calls.append(kw)
        return SimpleNamespace(status='incomplete', id='bad', usage=None, output=[], output_parsed=None)
    agent.client.responses.parse = incomplete
    with pytest.raises(AgentError):
        asyncio.run(agent.call('question', DrawingAnswer, dict(question='What fascia?')))
    agent.client.responses.parse = parse
    asyncio.run(agent.call('question', DrawingAnswer, dict(question='What fascia?')))
    assert len(calls) == 3, 'a failure is not cached'


def test_streamed_answers_are_parsed_before_being_cached(tmp_path):
    db, pid = setup(tmp_path)
    agent = Agents(db, pid)
    opened = []
    result = SimpleNamespace(status='completed', id='streamed', usage=None, output=[], output_parsed=answer())
    class Stream:
        async def __aenter__(self): opened.append(True); return self
        async def __aexit__(self, *args): pass
        async def __aiter__(self):
            yield SimpleNamespace(type='response.output_text.delta', delta='{}')
            yield SimpleNamespace(type='response.completed', response=result)
        async def get_final_response(self): return result
    agent.client = SimpleNamespace(responses=SimpleNamespace(stream=lambda **kw: Stream()))
    asyncio.run(agent.call('question', DrawingAnswer, {}))
    asyncio.run(agent.call('question', DrawingAnswer, {}))
    assert len(opened) == 1


def test_replayed_items_keep_wire_fields_without_sdk_parse_metadata():
    # The take-off conversation replays each response's items, including opaque reasoning, in the next request.
    class Item:
        def __init__(self, **fields): self.__dict__.update(fields)
        def model_dump(self, **kwargs): return dict(self.__dict__)
    call = Item(type='function_call', name='search_text', call_id='c1', arguments='{"pattern":"canopy","pages":null}', parsed_arguments={'pattern': 'canopy'})
    assert wire(call) == dict(type='function_call', name='search_text', call_id='c1', arguments='{"pattern":"canopy","pages":null}')
    assert wire(Item(type='reasoning', id='opaque', encrypted_content='encrypted'))['encrypted_content'] == 'encrypted'
    assert wire([dict(type='output_text', text='{}', parsed={})]) == [dict(type='output_text', text='{}')]


def test_streamed_quota_and_rate_errors_get_actionable_messages():
    import httpx
    from openai import APIError, RateLimitError
    from canopy.agents import safe_error
    request = httpx.Request('POST', 'https://api.openai.com/v1/responses')
    secret = 'You have no credits remaining. sk-proj-SECRET'
    streamed = APIError(secret, request, body=dict(type='insufficient_quota', code='credit_balance_exhausted', message=secret))
    assert safe_error(streamed).startswith('OpenAI credits exhausted') and 'SECRET' not in safe_error(streamed)
    status = RateLimitError(secret, response=httpx.Response(429, request=request), body=dict(type='insufficient_quota', code='insufficient_quota'))
    assert safe_error(status).startswith('OpenAI credits exhausted')
    assert safe_error(APIError('slow down', request, body=dict(type='requests', code='rate_limit_exceeded'))).startswith('OpenAI rate or quota limit')
    assert safe_error(APIError('boom', request, body=None)) == 'APIError'
