"""Model access through Apify's OpenRouter proxy (the apify/openrouter Actor).

The proxy speaks the OpenAI-compatible OpenRouter API and bills token usage to
the Apify account whose token is sent, which inside a run is the user's own
account. ONSQ holds no provider keys and pays no model costs. The token only
ever goes to the proxy host below.
"""
from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass, field

import aiohttp

PROXY_URL = 'https://openrouter.apify.actor/api/v1'
RETRYABLE = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529}
MAX_ATTEMPTS = 5
EMBED_BATCH = 64


class LLMError(Exception):
    """A request that failed after retries; the run carries on without it."""


class ModelError(LLMError):
    """The model itself cannot be used (unknown ID, rejected parameters)."""


class FatalLLMError(LLMError):
    """Nothing else can succeed either: bad token or no credit."""


@dataclass
class Completion:
    text: str
    served_model: str | None = None
    provider: str | None = None
    finish_reason: str | None = None
    usage: dict = field(default_factory=dict)
    temperature_dropped: bool = False


def _error_message(status: int, body) -> str:
    message = None
    if isinstance(body, dict):
        error = body.get('error')
        message = error.get('message') if isinstance(error, dict) else error
    return f'HTTP {status}: {str(message or body)[:300]}'


class OpenRouterClient:
    def __init__(self, token: str, *, concurrency: int = 8, base_url: str = PROXY_URL,
                 session: aiohttp.ClientSession | None = None, backoff: float = 1.0):
        if not token:
            raise FatalLLMError('No Apify token is available for the OpenRouter proxy')
        self._headers = {'Authorization': f'Bearer {token}', 'Content-Type': 'application/json'}
        self._base_url = base_url
        self._session = session
        self._own_session = session is None
        self._limit = asyncio.Semaphore(concurrency)
        self._backoff = backoff

    async def __aenter__(self):
        if self._session is None:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=180))
        return self

    async def __aexit__(self, *exc):
        if self._own_session and self._session is not None:
            await self._session.close()

    async def _post(self, path: str, payload: dict) -> dict:
        last = 'no attempt made'
        for attempt in range(MAX_ATTEMPTS):
            if attempt:
                await asyncio.sleep(self._backoff * 2 ** (attempt - 1) * (0.5 + random.random()))
            try:
                async with self._limit, self._session.post(self._base_url + path, json=payload,
                                                           headers=self._headers) as resp:
                    try:
                        body = await resp.json(content_type=None)
                    except ValueError:
                        body = (await resp.text())[:300]
                    status = resp.status
            except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                last = f'{type(exc).__name__}: {exc}'[:300]
                continue
            # OpenRouter can answer 200 with an error object when the upstream provider fails.
            if status == 200 and isinstance(body, dict) and body.get('error'):
                error = body['error']
                status = error.get('code', 502) if isinstance(error, dict) and isinstance(error.get('code'), int) else 502
            if status == 200:
                return body
            last = _error_message(status, body)
            if status in (401, 403):
                raise FatalLLMError(f'The OpenRouter proxy rejected the Apify token ({last})')
            if status == 402:
                raise FatalLLMError(f'The Apify account has no credit left for model calls ({last})')
            if status in (400, 404, 422):
                raise ModelError(last)
            if status not in RETRYABLE:
                raise LLMError(last)
        raise LLMError(f'Gave up after {MAX_ATTEMPTS} attempts: {last}')

    async def chat(self, model: str, messages: list[dict], *, temperature: float | None, max_tokens: int,
                   response_format: dict | None = None) -> Completion:
        payload = {'model': model, 'messages': messages, 'max_tokens': max_tokens}
        if temperature is not None:
            payload['temperature'] = temperature
        if response_format is not None:
            payload['response_format'] = response_format
        dropped = False
        try:
            body = await self._post('/chat/completions', payload)
        except ModelError as exc:
            # Some reasoning models reject sampling settings; ask again without them.
            if 'temperature' not in str(exc).lower() or 'temperature' not in payload:
                raise
            payload.pop('temperature')
            dropped = True
            body = await self._post('/chat/completions', payload)
        choices = body.get('choices') or [{}]
        message = choices[0].get('message') or {}
        content = message.get('content')
        if isinstance(content, list):
            content = ''.join(part.get('text', '') for part in content if isinstance(part, dict))
        return Completion(text=(content or '').strip(), served_model=body.get('model'), provider=body.get('provider'),
                          finish_reason=choices[0].get('finish_reason'), usage=body.get('usage') or {},
                          temperature_dropped=dropped)

    async def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH):
            batch = texts[start:start + EMBED_BATCH]
            body = await self._post('/embeddings', {'model': model, 'input': batch})
            data = sorted(body.get('data') or [], key=lambda row: row.get('index', 0))
            if len(data) != len(batch):
                raise LLMError(f'Embedding model returned {len(data)} vectors for {len(batch)} texts')
            vectors.extend(row['embedding'] for row in data)
        return vectors
