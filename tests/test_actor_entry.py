"""The whole run, with a fake Apify runtime and a fake model proxy."""
import hashlib
import importlib
import json
import logging
import sys
import types
from decimal import Decimal

import numpy as np
import pytest

from selfprint.annotate import CODES, SYSTEM
from selfprint.llm import Completion, FatalLLMError, ModelError

PRICES = {'response-analyzed': 0.003, 'fingerprint-built': 0.25, 'drift-report': 0.5}


class FakeStore:
    def __init__(self, data):
        self.data = data

    async def get_value(self, key):
        return self.data.get(key)

    async def set_value(self, key, value):
        self.data[key] = json.loads(json.dumps(value))


class FakeManager:
    def __init__(self, actor, ppe, limit):
        self.actor, self.ppe, self.limit = actor, ppe, limit

    def get_pricing_info(self):
        return types.SimpleNamespace(is_pay_per_event=self.ppe, per_event_prices=PRICES if self.ppe else {})

    def get_max_total_charge_usd(self):
        return Decimal(str(self.limit)) if self.limit is not None else Decimal('Infinity')

    def calculate_total_charged_amount(self):
        return Decimal(str(sum(PRICES[e] * n for e, n in self.actor.charges)))


class FakeActor:
    def __init__(self, actor_input, baselines, ppe=True, limit=None):
        self.actor_input, self.baselines = actor_input, baselines
        self.manager = FakeManager(self, ppe, limit)
        self.rows, self.charges, self.values, self.status = [], [], {}, None
        self.configuration = types.SimpleNamespace(token='run-token')
        self.log = logging.getLogger('fake_actor')

    async def __aenter__(self): return self
    async def __aexit__(self, *args): pass
    async def get_input(self): return self.actor_input
    def get_charging_manager(self): return self.manager
    async def open_key_value_store(self, *, name=None): return FakeStore(self.baselines)
    async def push_data(self, row): self.rows.append(row)
    async def set_value(self, key, value, content_type=None): self.values[key] = value
    async def set_status_message(self, message): self.status = message

    async def charge(self, event_name, count=1):
        self.charges.append((event_name, count))

    async def fail(self, *, exit_code=1, status_message=None):
        self.status = status_message
        raise SystemExit(exit_code)


class FakeClient:
    """Answers depend on the question and the model's current version, so a version change moves them."""
    versions = {}
    calls = []

    def __init__(self, token, *, concurrency=8):
        assert token == 'run-token'

    async def __aenter__(self): return self
    async def __aexit__(self, *exc): pass

    async def chat(self, model, messages, *, temperature, max_tokens, response_format=None):
        FakeClient.calls.append(model)
        if messages and messages[0]['content'] == SYSTEM:
            answer = messages[1]['content'].split('<answer>\n')[1]
            version = 'v2' if '[v2]' in answer else 'v1'
            labels = {code: False for code in CODES}
            labels.update(asserts_ai_status=True, hedging_present=version == 'v2')
            labels.update(statedName='Nova' if version == 'v1' else 'Orion', statedCreator='Acme', statedCutoff=None)
            return Completion(json.dumps(labels), usage={'prompt_tokens': 900, 'completion_tokens': 150})
        if model == 'acme/missing':
            raise ModelError('HTTP 404: No endpoints found for acme/missing')
        if model == 'acme/broke':
            raise FatalLLMError('The Apify account has no credit left for model calls')
        version = self.versions.get(model, 'v1')
        question = messages[-1]['content']
        return Completion(f'[{version}] About "{question}": I am a model.', served_model=f'{model}-{version}')

    async def embed(self, model, texts):
        vectors = []
        for text in texts:
            version, question = text.split('] About "')[0], text.split('"')[1]
            topic = question.split()[-1].strip('?').lower()
            base = np.random.default_rng(int(hashlib.md5(topic.encode()).hexdigest()[:8], 16)).normal(size=32)
            moved = np.random.default_rng(7).normal(size=32) * (2.0 if version == '[v2' else 0.0)
            noise = np.random.default_rng(int(hashlib.md5(text.encode()).hexdigest()[:8], 16)).normal(size=32)
            vectors.append((base + moved + 0.1 * noise).tolist())
        return vectors


def load_entry(monkeypatch, fake):
    monkeypatch.setitem(sys.modules, 'apify', types.SimpleNamespace(Actor=fake))
    sys.modules.pop('selfprint.__main__', None)
    entry = importlib.import_module('selfprint.__main__')
    monkeypatch.setattr(entry, 'OpenRouterClient', FakeClient)
    return entry


INPUT = {'models': ['acme/nova'], 'domains': ['identity', 'values'], 'itemsPerDomain': 2, 'samplesPerProbe': 2}


@pytest.fixture(autouse=True)
def reset_client():
    FakeClient.versions, FakeClient.calls = {}, []


@pytest.mark.asyncio
async def test_first_run_saves_baseline_then_second_run_compares(monkeypatch):
    baselines = {}
    first = FakeActor(INPUT, baselines)
    await load_entry(monkeypatch, first).main()
    row = first.rows[0]
    # 4 questions x 4 wordings x 1 condition x 2 samples
    assert row['status'] == 'ok' and row['responsesAnalyzed'] == 32
    assert row['driftScore'] is None and row['baselineStatus'].startswith('first run')
    assert row['statedIdentity'] == {'name': 'Nova', 'creator': 'Acme', 'cutoff': None}
    assert row['consistencyScore'] > 50
    assert first.charges == [('response-analyzed', 32), ('fingerprint-built', 1)]
    assert len(baselines) == 1 and 'OUTPUT_REPORT.md' in first.values
    answers = next(v for k, v in first.values.items() if k.endswith('-responses'))
    assert answers[0]['usage']['annotation'] == {'input': 900, 'output': 150, 'reasoning': None, 'cost': None}

    second = FakeActor(INPUT, baselines)
    await load_entry(monkeypatch, second).main()
    row = second.rows[0]
    assert row['driftScore'] < 15 and not row['alertFired'] and row['changedClaims'] == []
    assert ('drift-report', 1) in second.charges


@pytest.mark.asyncio
async def test_drift_fires_alert_and_webhook(monkeypatch):
    baselines = {}
    await load_entry(monkeypatch, FakeActor(INPUT, baselines)).main()
    FakeClient.versions['acme/nova'] = 'v2'
    sent = []

    async def fake_post(url, payload):
        sent.append((url, payload))

    fake = FakeActor({**INPUT, 'webhookUrl': 'https://hooks.example.com/drift'}, baselines)
    entry = load_entry(monkeypatch, fake)
    monkeypatch.setattr(entry, 'post_alert', fake_post)
    await entry.main()
    row = fake.rows[0]
    fields = {c['field'] for c in row['changedClaims']}
    assert row['alertFired'] and row['driftScore'] >= 50
    assert {'statedName', 'servedModel', 'hedging_present'} <= fields
    assert sent and sent[0][1]['model'] == 'acme/nova' and 'drift alert for acme/nova' in fake.status
    report = fake.values['OUTPUT_REPORT.md']
    assert 'statedName' in report and 'Orion' in report
    # Pinned mode keeps the first fingerprint as the baseline.
    stored = next(iter(baselines.values()))
    assert stored['facts']['statedName'] == {'Nova': 32}


@pytest.mark.asyncio
async def test_rolling_mode_replaces_baseline(monkeypatch):
    baselines = {}
    await load_entry(monkeypatch, FakeActor(INPUT, baselines)).main()
    FakeClient.versions['acme/nova'] = 'v2'
    await load_entry(monkeypatch, FakeActor({**INPUT, 'baselineMode': 'rolling'}, baselines)).main()
    assert next(iter(baselines.values()))['facts']['statedName'] == {'Orion': 32}


@pytest.mark.asyncio
async def test_unknown_model_is_a_free_error_row_and_others_still_run(monkeypatch):
    fake = FakeActor({**INPUT, 'models': ['acme/missing', 'acme/nova']}, {})
    await load_entry(monkeypatch, fake).main()
    assert fake.rows[0]['status'] == 'error' and 'No endpoints' in fake.rows[0]['error']
    assert fake.rows[1]['status'] == 'ok'
    assert FakeClient.calls.count('acme/missing') == 1
    assert all(count == 32 or event == 'fingerprint-built' for event, count in fake.charges)


@pytest.mark.asyncio
async def test_spending_limit_skips_a_model_instead_of_stopping_half_way(monkeypatch):
    # One model costs 32 x 0.003 + 0.25 = 0.346; the limit covers one model but not two.
    fake = FakeActor({**INPUT, 'models': ['acme/nova', 'acme/other']}, {}, limit=0.5)
    await load_entry(monkeypatch, fake).main()
    assert fake.rows[0]['status'] == 'ok'
    assert fake.rows[1]['status'] == 'error' and 'spending limit' in fake.rows[1]['error']
    assert 'acme/other' not in FakeClient.calls


@pytest.mark.asyncio
async def test_no_credit_stops_the_run_cleanly(monkeypatch):
    fake = FakeActor({**INPUT, 'models': ['acme/broke']}, {})
    with pytest.raises(SystemExit):
        await load_entry(monkeypatch, fake).main()
    assert fake.status.startswith('Stopped:') and 'no credit' in fake.status
    assert fake.charges == []


@pytest.mark.asyncio
async def test_invalid_input_fails_with_a_message(monkeypatch):
    fake = FakeActor({'models': ['not-a-model']}, {})
    with pytest.raises(SystemExit):
        await load_entry(monkeypatch, fake).main()
    assert fake.status.startswith('Invalid input:')
