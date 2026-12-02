import asyncio
import hashlib
import json
import time
import re
from pathlib import Path

from openai import APIError, AsyncOpenAI

from .config import anthropic_credentials, credentials, settings

PROMPTS = Path(__file__).parent / 'prompts'


class AgentError(RuntimeError):
    pass


def safe_error(exc):
    """SDK messages may contain key fragments, URLs or document text: never log them."""
    code = getattr(exc, 'status_code', None)
    name = type(exc).__name__
    if type(exc).__module__.startswith('anthropic'):
        return {401: 'Anthropic authentication failed. Check ANTHROPIC_API_KEY.', 403: 'Anthropic access denied for the configured model.',
                429: 'Anthropic rate limit reached. Retry after checking account limits.',
                400: 'Anthropic rejected the request. Check model, effort, context size and schema compatibility.',
                }.get(code, f'{name}' + (f' (HTTP {code})' if code else ''))
    # Errors streamed mid-response carry no HTTP status; their type/code identifiers are safe to read.
    if isinstance(exc, APIError):
        if exc.type == 'insufficient_quota' or exc.code in ('insufficient_quota', 'credit_balance_exhausted'):
            return 'OpenAI credits exhausted. Add credits in the OpenAI billing settings, then rerun to reuse cached results.'
        if exc.code == 'rate_limit_exceeded':
            code = 429
    if code == 401:
        return 'OpenAI authentication failed. Check the configured credential source.'
    if code == 403:
        return 'OpenAI access denied for the configured project/model.'
    if code == 429:
        return 'OpenAI rate or quota limit reached. Retry after checking account limits.'
    if code == 400:
        body = getattr(exc,'body',{})
        param = body.get('param') if isinstance(body,dict) else None
        suffix = f' Field: {param}.' if isinstance(param,str) and re.fullmatch(r'[A-Za-z0-9_.\[\]]{1,120}',param) else ''
        return 'OpenAI rejected the request. Check model, effort, context size and schema compatibility.'+suffix
    if isinstance(exc, AgentError):
        return str(exc)
    return f'{name}' + (f' (HTTP {code})' if code else '')


def wire(value):
    """Parsed streaming output contains SDK-only `parsed` fields; replay the wire items, including opaque reasoning, without them."""
    if hasattr(value, 'model_dump'):
        value = value.model_dump(exclude_none=True)
    if isinstance(value, dict):
        return {k: wire(v) for k, v in value.items() if k not in ('parsed', 'parsed_arguments')}
    if isinstance(value, list):
        return [wire(v) for v in value]
    return value


class Agents:
    def __init__(self, ledger, pid):
        self.ledger, self.pid = ledger, pid
        self.client = None
        self.claude = None
        self.client_lock = asyncio.Lock()

    async def close(self):
        if self.client:
            await self.client.close()
        if self.claude:
            await self.claude.close()

    async def connect(self):
        if not self.client:
            async with self.client_lock:
                if not self.client:
                    key, _ = await asyncio.to_thread(credentials)
                    self.client = AsyncOpenAI(api_key=key, timeout=180, max_retries=0)
        return self.client

    async def anthropic(self):
        if not self.claude:
            async with self.client_lock:
                if not self.claude:
                    from anthropic import AsyncAnthropic
                    key = await asyncio.to_thread(anthropic_credentials)
                    self.claude = AsyncAnthropic(api_key=key, timeout=900, max_retries=3)
        return self.claude

    async def message(self, role, **params):
        """One streamed Claude request (beta namespace when betas are set); progress is logged as for OpenAI requests."""
        client = await self.anthropic()
        messages = client.beta.messages if params.get('betas') else client.messages
        started = last_report = time.monotonic()
        characters = 0
        async with messages.stream(**params) as stream:
            async for event in stream:
                if event.type == 'content_block_delta' and getattr(event.delta, 'type', '') == 'text_delta':
                    characters += len(event.delta.text)
                if time.monotonic()-last_report >= 10:
                    self.ledger.event(self.pid, 'agent_progress', dict(role=role, elapsed_ms=round((time.monotonic()-started)*1000),
                                                                      output_characters=characters))
                    last_report = time.monotonic()
            return await stream.get_final_message()

    async def request(self, role, **params):
        # Streaming reports actual progress and avoids a long silent read while
        # large structured results are generated. The outer stage deadline still
        # bounds the entire operation; only a complete parsed result is accepted.
        if not hasattr(self.client.responses, 'stream'):
            return await self.client.responses.parse(**params)
        started = last_report = time.monotonic()
        characters = non_whitespace = 0
        terminal = None
        async with self.client.responses.stream(**params) as stream:
            async for event in stream:
                if event.type == 'response.output_text.delta':
                    characters += len(event.delta)
                    non_whitespace += len(event.delta.strip())
                if event.type in ('response.completed','response.incomplete','response.failed'):
                    terminal = event.response
                if time.monotonic()-last_report >= 10:
                    self.ledger.event(self.pid, 'agent_progress', dict(role=role, elapsed_ms=round((time.monotonic()-started)*1000),
                        output_characters=characters, non_whitespace_characters=non_whitespace))
                    last_report = time.monotonic()
            if terminal is not None and terminal.status != 'completed':
                return terminal
            return await stream.get_final_response()

    async def call(self, role, schema, payload, images=None):
        """One structured request without tools, used for the Builder's drawing questions (prompts/{role}.md).
        Successful results are cached by prompt, payload, images, model, effort, schema and source PDF."""
        model, effort = settings.question_model, settings.question_effort
        prompt = (PROMPTS / f'{role}.md').read_text(encoding='utf-8')
        serialized = json.dumps(payload, sort_keys=True, separators=(',', ':'))
        image_items = images or []
        # Page images precede the request-specific JSON so calls over the same sheets share a cached prefix.
        content = image_items + [dict(type='input_text', text=serialized)]
        prefix_digest = hashlib.sha256(json.dumps(image_items[:2], sort_keys=True).encode()).hexdigest()
        cache_key = hashlib.sha256(json.dumps(dict(prompt=prompt, payload=payload, images=image_items, model=model, effort=effort,
                                                    schema=schema.model_json_schema(), source=self.ledger.project(self.pid).get('digest')),
                                             sort_keys=True).encode()).hexdigest()
        cached = self.ledger.cached(cache_key)
        if cached:
            self.ledger.event(self.pid, 'cache', dict(message=f'{role}: reused validated result', role=role, model=model))
            return schema.model_validate(cached)
        await self.connect()
        self.ledger.event(self.pid, 'agent_started', dict(message=f'{role}: {model} · {effort}', role=role, model=model))
        started = time.monotonic()
        async with asyncio.timeout(360):
            response = await self.request(role, model=model, reasoning={'effort': effort}, store=False,
                                          input=[dict(role='system', content=prompt), dict(role='user', content=content)],
                                          tools=[], prompt_cache_key=f'canopy-{role}-{prefix_digest[:24]}',
                                          text_format=schema, max_output_tokens=24000)
        usage = response.usage.model_dump() if response.usage else {}
        self.ledger.event(self.pid, 'usage', dict(message=f'{role}: response received', role=role, model=model,
                                                  response_id=response.id, usage=usage, turn=0, elapsed_ms=round((time.monotonic()-started)*1000)))
        if response.status != 'completed':
            raise AgentError(f'{role}: incomplete output; no result accepted')
        if response.output_parsed is None:
            raise AgentError(f'{role}: refusal or missing structured result; no result accepted')
        self.ledger.cache(cache_key, response.output_parsed.model_dump())
        return response.output_parsed
