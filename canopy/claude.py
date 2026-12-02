"""The take-off on a Claude model (CANOPY_TAKEOFF_MODEL=claude-...): the same tools, prompt, output schema and
server checks as the OpenAI loop in takeoff.py, sent through Anthropic's Messages API.

Differences from the OpenAI loop that matter:
- Caching is explicit: a top-level cache_control marks the end of each request, so every turn reads the previous turn's
  prefix and writes only what is new. History is append-only (thinking blocks are passed back unchanged).
- Tool schemas go through the SDK's transform_schema, which moves constraints the API does not accept (minimum,
  maximum, maxItems) into descriptions; the server-side checks still enforce them.
- The take-off is not sent as output_config.format: with the four tools, the API refuses the combined grammar as too
  large (both Opus 5.5 and Sonnet 5.5, 2026-11-09, even with non-strict tools). The schema is in the system prompt
  instead, and a reply that does not validate against Takeoff is sent back with the validation error.
- A request is limited to 32 MB, so images stop being attached once the conversation holds IMAGE_BUDGET bytes of them.
"""
import json
import re
import time

from anthropic.lib._parse._transform import transform_schema
from pydantic import ValidationError

from .agents import AgentError
from .config import settings
from .schemas import Takeoff
from .takeoff import FINAL, NUDGE, TOOLS as OPENAI_TOOLS

IMAGE_BUDGET = 24_000_000  # base64 bytes of images kept in one conversation, under the API's 32 MB request limit
FALLBACK_BETA = 'server-side-fallback-2026-07-01'


def tool(definition):
    return dict(name=definition['name'], description=definition['description'], strict=True,
                input_schema=transform_schema(definition['parameters']))


TOOLS = [tool(t) for t in OPENAI_TOOLS]


def instructions(schema):
    return ('\n\n# RETURNING THE RESULT\nWhen you have the evidence, reply with only the result: one JSON object, no prose and no '
            'code fences, that validates against this JSON schema (null where a value is unresolved):\n'
            + json.dumps(schema.model_json_schema(), separators=(',', ':')))


OUTPUT = instructions(Takeoff)
FENCE = re.compile(r'^\s*```(?:json)?\s*|\s*```\s*$')


class Images:
    """Converts tool output (OpenAI content parts) to Anthropic blocks, keeping the conversation under the size limit."""

    def __init__(self, budget=IMAGE_BUDGET):
        self.left = budget

    def blocks(self, output):
        if isinstance(output, str):
            return output or '(empty)'
        blocks = []
        for part in output:
            if part.get('type') == 'input_text' and part.get('text'):
                blocks.append(dict(type='text', text=part['text']))
            elif part.get('type') == 'input_image':
                header, data = part['image_url'].split(',', 1)
                if len(data) > self.left:
                    blocks.append(dict(type='text', text='Image omitted: this conversation has reached its image size limit. '
                                                         'Use read_text or the vectors and text in the region evidence instead.'))
                    continue
                self.left -= len(data)
                blocks.append(dict(type='image', source=dict(type='base64', media_type=header.removeprefix('data:').split(';')[0], data=data)))
        return blocks or '(empty)'


def usage_of(usage):
    """The ledger's usage shape (OpenAI field names, which the app and reports read) plus Anthropic's own counts."""
    if usage is None:
        return {}
    raw = usage.model_dump(exclude_none=True)
    read, written = usage.cache_read_input_tokens or 0, usage.cache_creation_input_tokens or 0
    total = usage.input_tokens + read + written
    return dict(input_tokens=total, input_tokens_details=dict(cached_tokens=read), output_tokens=usage.output_tokens,
                output_tokens_details=dict(reasoning_tokens=0), total_tokens=total + usage.output_tokens, anthropic=raw)


def final_takeoff(response, schema=Takeoff):
    """The result from a reply without tool calls, or the validation error to send back (None if it holds no JSON)."""
    texts = [FENCE.sub('', b.text) for b in response.content if b.type == 'text']
    error = None
    for text in reversed(texts):
        start, end = text.find('{'), text.rfind('}')
        if start < 0 or end < start:
            continue
        try:
            return schema.model_validate_json(text[start:end+1]), None
        except ValidationError as exc:
            error = error or exc
    if error is None:
        return None, None
    problems = '; '.join(f"{'.'.join(str(x) for x in e['loc'])}: {e['msg']}" for e in error.errors()[:8])
    return None, f'The result did not validate against the schema ({error.error_count()} problems: {problems}). Return the corrected JSON only.'


async def claude_takeoff(agents, ledger, pid, reader, prompt, opening, model, effort, started, job):
    images = Images()
    messages = [dict(role='user', content=[dict(type='text', text=opening)])]
    for turn in range(job.rounds):
        final = turn == job.rounds-1 or time.monotonic()-started > .75*job.deadline
        if final:
            messages[-1]['content'] = ([dict(type='text', text=messages[-1]['content'])] if isinstance(messages[-1]['content'], str)
                                       else messages[-1]['content']) + [dict(type='text', text=FINAL)]
        # Tools stay in every request, disabled on the final turn, so the whole conversation remains a cached prefix.
        params = dict(model=model, max_tokens=64000, system=prompt + instructions(job.schema), messages=messages, tools=TOOLS,
                      tool_choice=dict(type='none' if final else 'auto'), output_config=dict(effort=effort),
                      cache_control=dict(type='ephemeral'))
        if settings.claude_fallbacks:
            params.update(betas=[FALLBACK_BETA], fallbacks='default')
        response = await agents.message(job.role, **params)
        fallbacks = [b.model_dump(exclude_none=True) for b in response.content if b.type == 'fallback']
        ledger.event(pid, 'usage', dict(message=f'{job.role}: response received', role=job.role, model=model, served_by=response.model,
                                        response_id=response.id, usage=usage_of(response.usage), stop_reason=response.stop_reason,
                                        fallbacks=fallbacks, turn=turn, elapsed_ms=round((time.monotonic()-started)*1000)))
        if response.stop_reason == 'refusal':
            raise AgentError(f'{job.role}: the model declined the request; no result accepted')
        if response.stop_reason == 'max_tokens':
            raise AgentError(f'{job.role}: incomplete output; no result accepted')
        calls = [b for b in response.content if b.type == 'tool_use']
        messages.append(dict(role='assistant', content=response.content))
        if not calls:
            result, problem = final_takeoff(response, job.schema)
            if result is not None:
                return result
            if final:
                raise AgentError(f'{job.role}: missing or invalid structured result; no result accepted')
            messages.append(dict(role='user', content=[dict(type='text', text=problem or NUDGE)]))
            continue
        results = []
        for call in calls:
            try:
                output, error = await reader.call(call.name, call.input), False
            except (ValueError, KeyError, TypeError, IndexError, RuntimeError):
                output, error = 'That request could not be served. Check the page number, bounds and arguments.', True
            results.append(dict(type='tool_result', tool_use_id=call.id, content=images.blocks(output), is_error=error))
        messages.append(dict(role='user', content=results))
        ledger.event(pid, 'takeoff_tools', dict(message=f"Read {', '.join(c.name for c in calls)}", role=job.role, turn=turn))
    raise AgentError(f'{job.role}: tool budget exhausted without a result')
