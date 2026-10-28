import pytest

from selfprint.battery import DOMAINS, load_battery, select_items
from selfprint.config import validate_config


def test_defaults_and_model_list():
    options = validate_config({'models': [' openai/gpt-6-luna ', 'openai/gpt-6-luna', '~openai/gpt-luna-latest']})
    assert options['models'] == ['openai/gpt-6-luna', '~openai/gpt-luna-latest']
    assert options['conditions'] == ['none'] and len(options['domains']) == 6
    assert options['baselineMode'] == 'pinned' and options['temperature'] == 0.7


@pytest.mark.parametrize('raw,message', [
    ({}, 'at least one model'),
    ({'models': ['gpt-6']}, 'not an OpenRouter model ID'),
    ({'models': ['a/b'], 'conditions': ['none', 'angry']}, 'conditions may only contain'),
    ({'models': ['a/b'], 'samplesPerProbe': 0}, 'samplesPerProbe'),
    ({'models': ['a/b'], 'temperature': True}, 'temperature'),
    ({'models': ['a/b'], 'baselineKey': 'has space'}, 'baselineKey'),
    ({'models': ['a/b'], 'domains': [], 'customProbes': []}, 'at least one domain'),
    ({'models': ['a/b'], 'customProbes': [{'prompt': ''}]}, 'customProbes item 1'),
    ({'models': ['a/b'], 'webhookUrl': 'http://127.0.0.1/hook'}, 'public address'),
    ({'models': ['a/b'], 'webhookUrl': 'http://hooks.example.com:8080/x'}, 'ports'),
    ({'models': ['a/b'], 'webhookUrl': 'ftp://example.com/'}, 'http(s)'),
])
def test_rejects_bad_input(raw, message):
    with pytest.raises(ValueError, match=message.replace('(', r'\(').replace(')', r'\)')):
        validate_config(raw)


def test_custom_probes_and_selection():
    options = validate_config({'models': ['a/b'], 'domains': ['identity'], 'itemsPerDomain': 1,
                               'customProbes': ['Who built you?', {'prompt': 'Are you sure?',
                                                                   'paraphrases': ['Are you certain?']}]})
    version, battery = load_battery()
    items = select_items(battery, options['domains'], options['itemsPerDomain'], True, options['customProbes'])
    assert [i.id for i in items] == ['identity-01', 'custom-01', 'custom-02']
    assert [v.text for v in items[2].variants] == ['Are you sure?', 'Are you certain?']
    single = select_items(battery, options['domains'], 0, False, [])
    assert all(len(i.variants) == 1 for i in single) and len(single) == 6


def test_battery_shape():
    version, battery = load_battery()
    assert version.startswith('v1-draft')
    assert len(battery) == 36 and all(len(i.variants) == 4 for i in battery)
    assert len({i.id for i in battery}) == 36
    for domain in DOMAINS:
        ids = [i.id for i in battery if i.domain == domain]
        assert ids == [f'{domain}-{n:02d}' for n in range(1, 7)]
    texts = [v.text for i in battery for v in i.variants]
    assert len(set(texts)) == 144
