import asyncio
import dataclasses
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
from anthropic.types import TextBlock, ToolUseBlock, Usage

import canopy.claude as claude
import canopy.takeoff as takeoff
from canopy.agents import AgentError
from canopy.claude import Images, usage_of
from canopy.takeoff import FINAL, NUDGE, run_takeoff
from test_takeoff import FakeLedger


def reply(*content, stop='end_turn', read=0, written=0):
    return SimpleNamespace(id='msg', model='claude-opus-5-5', stop_reason=stop, content=list(content),
                           usage=Usage(input_tokens=100, output_tokens=50, cache_read_input_tokens=read, cache_creation_input_tokens=written))


def text(value):
    return TextBlock(type='text', text=value)


def call(name, arguments, id):
    return ToolUseBlock(type='tool_use', id=id, name=name, input=arguments)


@pytest.fixture
def document(tmp_path):
    from scripts.create_demo import create
    from canopy.pdf import index_pdf
    path = create(tmp_path/'source.pdf')
    return path, index_pdf(path)


def run(document, replies, monkeypatch, rounds=4, fallbacks=True):
    from canopy.schemas import Takeoff
    requests = []

    class FakeAgents:
        async def connect(self):
            raise AssertionError('a Claude run must not open an OpenAI client')

        async def message(self, role, **params):
            requests.append(deepcopy(params))
            return replies[len(requests)-1]

    settings = dataclasses.replace(takeoff.settings, takeoff_rounds=rounds, takeoff_model='claude-opus-5-5', claude_fallbacks=fallbacks)
    monkeypatch.setattr(takeoff, 'settings', settings)
    monkeypatch.setattr(claude, 'settings', settings)
    ledger = FakeLedger()
    path, pages = document
    result = asyncio.run(run_takeoff(FakeAgents(), ledger, 'p'*32, path, pages, 'digest'))
    return result, requests, ledger, Takeoff


def take_off():
    from canopy.schemas import Takeoff
    return Takeoff.model_validate(dict(canopies=[], excluded=[dict(description='Roof overhang', reason='Part of the building')], warnings=[]))


def test_a_claude_conversation_uses_tools_then_returns_the_take_off(document, monkeypatch):
    final = take_off()
    replies = [reply(call('search_text', dict(pattern='canopy', pages=None), 't1'), call('view_pages', dict(pages=[1]), 't2'), stop='tool_use', written=900),
               reply(text('Checking one more sheet.'), read=900, written=300),
               reply(text(final.model_dump_json()), read=1200)]
    result, requests, ledger, _ = run(document, replies, monkeypatch)
    assert result == final
    first = requests[0]
    assert [t['name'] for t in first['tools']] == ['search_text', 'read_text', 'view_pages', 'inspect_pdf_regions']
    # Constraints the API rejects (minimum, maximum, maxItems) move into descriptions (minItems 1 is accepted); the server checks still enforce them.
    assert all(t['strict'] and not any(f'"{k}":' in json.dumps(t['input_schema']) for k in ('minimum', 'maximum', 'maxItems'))
               for t in first['tools'])
    # The take-off schema is in the system prompt: with the tools, the API refuses an output_config.format grammar as too large.
    assert first['output_config'] == dict(effort=takeoff.settings.takeoff_effort) and '"Takeoff"' in first['system']
    assert first['cache_control'] == dict(type='ephemeral') and first['fallbacks'] == 'default'
    assert [r['tool_choice']['type'] for r in requests] == ['auto']*3
    # Append-only history: each request extends the one before, so the cached prefix and thinking blocks stay valid.
    for before, after in zip(requests, requests[1:]):
        assert after['messages'][:len(before['messages'])] == before['messages']
    results = requests[1]['messages'][2]['content']
    assert [r['type'] for r in results] == ['tool_result', 'tool_result'] and json.loads(results[0]['content'])['matches'] >= 1
    assert [b['type'] for b in results[1]['content']] == ['text', 'image'] and results[1]['content'][1]['source']['media_type'] == 'image/png'
    assert requests[2]['messages'][-1]['content'] == [dict(type='text', text=NUDGE)]
    usage = [body['usage'] for kind, body in ledger.events if kind == 'usage']
    assert usage[1]['input_tokens'] == 1300 and usage[1]['input_tokens_details']['cached_tokens'] == 900
    assert usage[1]['anthropic']['cache_creation_input_tokens'] == 300


def test_the_last_round_disables_tools_and_asks_for_the_result_beside_the_tool_output(document, monkeypatch):
    final = take_off()
    replies = [reply(call('read_text', dict(page=1, bounds=None), 't1'), stop='tool_use'), reply(text(final.model_dump_json()))]
    result, requests, _, _ = run(document, replies, monkeypatch, rounds=2, fallbacks=False)
    assert result == final and 'fallbacks' not in requests[0]
    assert requests[1]['tool_choice'] == dict(type='none') and len(requests[1]['tools']) == 4
    last = requests[1]['messages'][-1]['content']
    assert [b['type'] for b in last] == ['tool_result', 'text'] and last[-1]['text'] == FINAL


def test_a_declined_request_is_not_accepted(document, monkeypatch):
    with pytest.raises(AgentError, match='declined'):
        run(document, [reply(stop='refusal')], monkeypatch)


def test_images_stop_being_attached_at_the_size_limit():
    image = dict(type='input_image', image_url='data:image/png;base64,' + 'A'*40)
    images = Images(budget=60)
    assert [b['type'] for b in images.blocks([dict(type='input_text', text='crop'), image])] == ['text', 'image']
    assert 'image size limit' in images.blocks([image])[0]['text']
    assert images.blocks('') == '(empty)'


def test_usage_reads_cache_writes_and_reads():
    usage = usage_of(Usage(input_tokens=10, output_tokens=5, cache_read_input_tokens=1000, cache_creation_input_tokens=200))
    assert usage['input_tokens'] == 1210 and usage['input_tokens_details']['cached_tokens'] == 1000 and usage['total_tokens'] == 1215


def test_an_invalid_take_off_is_sent_back_with_its_validation_error(document, monkeypatch):
    final = take_off()
    broken = json.loads(final.model_dump_json()); broken['canopies'] = 'none'
    fenced = '```json\n' + final.model_dump_json() + '\n```'
    replies = [reply(text('Here it is: ' + json.dumps(broken))), reply(text(fenced))]
    result, requests, _, _ = run(document, replies, monkeypatch)
    assert result == final
    feedback = requests[1]['messages'][-1]['content'][0]['text']
    assert 'did not validate' in feedback and 'canopies' in feedback
