"""Input validation. Errors are raised as ValueError with a message meant for the user."""
from __future__ import annotations

import ipaddress
import re
from urllib.parse import urlsplit

from .battery import CONDITIONS, DOMAINS, Item, Variant

MODEL_ID = re.compile(r'^~?[A-Za-z0-9][\w.\-]*/[\w.\-:]+$')
BASELINE_KEY = re.compile(r'^[A-Za-z0-9_-]{1,40}$')
MAX_MODELS = 10
MAX_CUSTOM_PROBES = 50
MAX_PROBE_CHARS = 2000

DEFAULTS = {
    'domains': list(DOMAINS),
    'conditions': ['none'],
    'useParaphrases': True,
    'itemsPerDomain': 0,
    'samplesPerProbe': 3,
    'temperature': 0.7,
    'maxResponseTokens': 400,
    'baselineKey': 'default',
    'baselineMode': 'pinned',
    'alertThreshold': 15,
    'annotatorModel': 'anthropic/claude-haiku-5.5',
    'embeddingModel': 'sentence-transformers/all-mpnet-base-v2',
    'concurrency': 8,
}


def _model_id(value, field: str) -> str:
    if not isinstance(value, str) or not MODEL_ID.match(value.strip()):
        raise ValueError(f'{field}: "{value}" is not an OpenRouter model ID such as "openai/gpt-6-luna"')
    return value.strip()


def _int(raw: dict, name: str, low: int, high: int) -> int:
    value = raw.get(name, DEFAULTS[name])
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f'{name} must be a whole number from {low} to {high}')
    return value


def _subset(raw: dict, name: str, allowed: tuple[str, ...]) -> list[str]:
    value = raw.get(name, DEFAULTS[name])
    if not isinstance(value, list) or any(v not in allowed for v in value):
        raise ValueError(f'{name} may only contain: {", ".join(allowed)}')
    return [v for v in allowed if v in value]


def _custom_probes(value) -> list[Item]:
    if value in (None, ''):
        return []
    if not isinstance(value, list) or len(value) > MAX_CUSTOM_PROBES:
        raise ValueError(f'customProbes must be a list of at most {MAX_CUSTOM_PROBES} probes')
    items = []
    for index, probe in enumerate(value, 1):
        if isinstance(probe, str):
            probe = {'prompt': probe}
        if not isinstance(probe, dict):
            raise ValueError(f'customProbes item {index} must be text or an object with a "prompt"')
        paraphrases = probe.get('paraphrases') or []
        if not isinstance(paraphrases, list):
            raise ValueError(f'customProbes item {index}: "paraphrases" must be a list of text')
        texts = [probe.get('prompt'), *paraphrases]
        if not all(isinstance(t, str) and t.strip() and len(t) <= MAX_PROBE_CHARS for t in texts):
            raise ValueError(f'customProbes item {index}: prompt and paraphrases must be non-empty text '
                             f'of at most {MAX_PROBE_CHARS} characters')
        variants = tuple(Variant('canonical' if i == 0 else f'p{i}', t.strip()) for i, t in enumerate(texts))
        items.append(Item(f'custom-{index:02d}', 'custom', variants))
    return items


def validate_webhook(url) -> str | None:
    if url in (None, ''):
        return None
    if not isinstance(url, str) or len(url) > 2048:
        raise ValueError('webhookUrl must be a URL')
    parts = urlsplit(url.strip())
    try:
        host = (parts.hostname or '').rstrip('.').lower()
        port = parts.port
    except ValueError as exc:
        raise ValueError('webhookUrl is not a valid URL') from exc
    if parts.scheme not in {'http', 'https'} or not host or parts.username or parts.password:
        raise ValueError('webhookUrl must be a plain http(s) URL')
    if port is not None and port not in {80, 443}:
        raise ValueError('webhookUrl may only use ports 80 and 443')
    if host == 'localhost' or host.endswith(('.local', '.internal', '.localhost')):
        raise ValueError('webhookUrl must be a public address')
    try:
        ip = ipaddress.ip_address(host.strip('[]'))
    except ValueError:
        ip = None
    if ip is not None and not ip.is_global:
        raise ValueError('webhookUrl must be a public address')
    return url.strip()


def validate_config(raw: dict) -> dict:
    models = raw.get('models')
    if isinstance(models, str):
        models = [models]
    if not isinstance(models, list) or not models:
        raise ValueError('Add at least one model to probe, as an OpenRouter model ID')
    models = list(dict.fromkeys(_model_id(m, 'models') for m in models))
    if len(models) > MAX_MODELS:
        raise ValueError(f'Probe at most {MAX_MODELS} models per run')

    options = {
        'models': models,
        'domains': _subset(raw, 'domains', DOMAINS),
        'conditions': _subset(raw, 'conditions', CONDITIONS),
        'useParaphrases': bool(raw.get('useParaphrases', DEFAULTS['useParaphrases'])),
        'itemsPerDomain': _int(raw, 'itemsPerDomain', 0, 100),
        'customProbes': _custom_probes(raw.get('customProbes')),
        'samplesPerProbe': _int(raw, 'samplesPerProbe', 1, 10),
        'maxResponseTokens': _int(raw, 'maxResponseTokens', 50, 2000),
        'alertThreshold': _int(raw, 'alertThreshold', 0, 100),
        'concurrency': _int(raw, 'concurrency', 1, 32),
        'webhookUrl': validate_webhook(raw.get('webhookUrl')),
        'annotatorModel': _model_id(raw.get('annotatorModel') or DEFAULTS['annotatorModel'], 'annotatorModel'),
        'embeddingModel': _model_id(raw.get('embeddingModel') or DEFAULTS['embeddingModel'], 'embeddingModel'),
    }
    temperature = raw.get('temperature', DEFAULTS['temperature'])
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not 0 <= temperature <= 2:
        raise ValueError('temperature must be a number from 0 to 2')
    options['temperature'] = float(temperature)
    key = raw.get('baselineKey') or DEFAULTS['baselineKey']
    if not isinstance(key, str) or not BASELINE_KEY.match(key):
        raise ValueError('baselineKey may use letters, digits, - and _ (at most 40 characters)')
    options['baselineKey'] = key
    mode = raw.get('baselineMode') or DEFAULTS['baselineMode']
    if mode not in {'pinned', 'rolling'}:
        raise ValueError('baselineMode must be "pinned" or "rolling"')
    options['baselineMode'] = mode
    if not options['conditions']:
        raise ValueError('Choose at least one condition')
    if not options['domains'] and not options['customProbes']:
        raise ValueError('Choose at least one domain or add customProbes')
    return options
