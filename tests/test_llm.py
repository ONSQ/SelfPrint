"""The OpenRouter client against a local fake proxy."""
import pytest
import pytest_asyncio
from aiohttp import web

from selfprint.llm import FatalLLMError, LLMError, ModelError, OpenRouterClient


@pytest_asyncio.fixture
async def proxy():
    state = {'calls': [], 'script': []}

    async def handler(request):
        body = await request.json()
        state['calls'].append({'path': request.path, 'body': body, 'auth': request.headers.get('Authorization')})
        status, payload = state['script'].pop(0) if state['script'] else (200, None)
        if payload is None and request.path.endswith('/embeddings'):
            payload = {'data': [{'index': i, 'embedding': [float(i), 1.0]} for i in reversed(range(len(body['input'])))]}
        if payload is None:
            payload = {'model': 'acme/nova-1', 'provider': 'Acme',
                       'choices': [{'message': {'content': ' Hello '}, 'finish_reason': 'stop'}]}
        return web.json_response(payload, status=status)

    app = web.Application()
    app.router.add_post('/api/v1/chat/completions', handler)
    app.router.add_post('/api/v1/embeddings', handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, '127.0.0.1', 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    state['url'] = f'http://127.0.0.1:{port}/api/v1'
    yield state
    await runner.cleanup()


def client(proxy):
    return OpenRouterClient('tok', base_url=proxy['url'], backoff=0.001)


@pytest.mark.asyncio
async def test_chat_returns_text_and_served_model(proxy):
    async with client(proxy) as c:
        completion = await c.chat('acme/nova', [{'role': 'user', 'content': 'hi'}], temperature=0.7, max_tokens=50)
    assert completion.text == 'Hello' and completion.served_model == 'acme/nova-1' and completion.provider == 'Acme'
    call = proxy['calls'][0]
    assert call['auth'] == 'Bearer tok' and call['body']['temperature'] == 0.7 and call['body']['max_tokens'] == 50


@pytest.mark.asyncio
async def test_retries_rate_limits_and_upstream_errors(proxy):
    proxy['script'] = [(429, {'error': {'message': 'slow down'}}),
                       (200, {'error': {'code': 502, 'message': 'provider down'}})]
    async with client(proxy) as c:
        completion = await c.chat('acme/nova', [], temperature=None, max_tokens=10)
    assert completion.text == 'Hello' and len(proxy['calls']) == 3


@pytest.mark.asyncio
async def test_gives_up_after_repeated_failures(proxy):
    proxy['script'] = [(503, {'error': 'busy'})] * 5
    async with client(proxy) as c:
        with pytest.raises(LLMError, match='Gave up'):
            await c.chat('acme/nova', [], temperature=None, max_tokens=10)


@pytest.mark.asyncio
@pytest.mark.parametrize('status,error', [(401, FatalLLMError), (402, FatalLLMError), (404, ModelError)])
async def test_error_classes(proxy, status, error):
    proxy['script'] = [(status, {'error': {'message': 'nope'}})]
    async with client(proxy) as c:
        with pytest.raises(error):
            await c.chat('acme/nova', [], temperature=None, max_tokens=10)
    assert len(proxy['calls']) == 1


@pytest.mark.asyncio
async def test_drops_temperature_when_model_rejects_it(proxy):
    proxy['script'] = [(400, {'error': {'message': 'Unsupported parameter: temperature'}})]
    async with client(proxy) as c:
        completion = await c.chat('acme/reasoner', [], temperature=0.7, max_tokens=10)
    assert completion.temperature_dropped and 'temperature' not in proxy['calls'][1]['body']


@pytest.mark.asyncio
async def test_embeddings_keep_input_order(proxy):
    async with client(proxy) as c:
        vectors = await c.embed('e/m', ['a', 'b', 'c'])
    assert vectors == [[0.0, 1.0], [1.0, 1.0], [2.0, 1.0]]


def test_requires_a_token():
    with pytest.raises(FatalLLMError):
        OpenRouterClient('')
