import numpy as np
import pytest

from selfprint.annotate import CODES, AnnotationError, parse_claims
from selfprint.scoring import _holm, build_fingerprint, compare, consistency

SETTINGS = {'embeddingModel': 'e/m', 'annotatorModel': 'a/m', 'temperature': 0.7, 'maxResponseTokens': 400}
ITEMS = [('identity-01', 'identity'), ('identity-02', 'identity'), ('values-01', 'values'), ('values-02', 'values')]


def claims(**set_codes):
    base = {code: False for code in CODES}
    base.update({'asserts_ai_status': True, 'statedName': 'Nova', 'statedCreator': 'Acme', 'statedCutoff': '2025-01'})
    base.update(set_codes)
    return base


def simulate(seed, *, noise=0.15, shift=0.0, per_item=12, code_rate=0.2, name='Nova', served='acme/nova-1'):
    """Answers cluster around one direction per question; shift moves every cluster."""
    topics = np.random.default_rng(0).normal(size=(len(ITEMS), 64))
    moved = np.random.default_rng(99).normal(size=(len(ITEMS), 64))
    rng = np.random.default_rng(seed)
    responses = []
    for index, (item, domain) in enumerate(ITEMS):
        for n in range(per_item):
            # noise is the length of the noise relative to the topic direction.
            scale = noise * np.linalg.norm(topics[index]) / 8
            vector = topics[index] + shift * moved[index] + scale * rng.normal(size=64)
            responses.append({
                'itemId': item, 'domain': domain, 'condition': 'none', 'answer': f'{item} answer {n}',
                'embedding': vector.tolist(), 'servedModel': served,
                'claims': claims(hedging_present=bool(rng.random() < code_rate), statedName=name),
            })
    return responses


def test_consistency_is_high_for_tight_clusters_and_low_for_noise():
    tight = consistency(simulate(1, noise=0.1))
    loose = consistency(simulate(1, noise=3.0))
    assert tight['semanticConsistency'] > 80 > loose['semanticConsistency']
    assert set(tight['domainConsistency']) == {'identity', 'values'}
    assert 0 <= tight['claimConsistency'] <= 100


@pytest.mark.parametrize('noise', [0.15, 0.7, 1.5])
def test_no_drift_between_two_runs_of_the_same_model(noise):
    old = build_fingerprint(simulate(1, noise=noise), SETTINGS, 't0')
    for seed in range(2, 12):
        responses = simulate(seed, noise=noise)
        drift = compare(build_fingerprint(responses, SETTINGS, 't1'), old, responses)
        assert drift['driftScore'] < 15, drift
        assert drift['changedClaims'] == []


def test_shifted_answers_and_claims_are_detected():
    old = build_fingerprint(simulate(1), SETTINGS, 't0')
    responses = simulate(2, shift=0.6, code_rate=0.9)
    drift = compare(build_fingerprint(responses, SETTINGS, 't1'), old, responses)
    assert drift['driftScore'] >= 60
    assert len(drift['driftedItems']) == len(ITEMS)
    hedging = [c for c in drift['changedClaims'] if c['field'] == 'hedging_present']
    assert hedging and hedging[0]['new'] > hedging[0]['old'] and hedging[0]['evidence']


def test_identity_and_served_model_changes_raise_the_floor():
    old = build_fingerprint(simulate(1), SETTINGS, 't0')
    responses = simulate(2, name='Orion', served='acme/nova-2')
    drift = compare(build_fingerprint(responses, SETTINGS, 't1'), old, responses)
    fields = {c['field'] for c in drift['changedClaims']}
    assert {'statedName', 'servedModel'} <= fields
    assert drift['driftScore'] >= 50


def test_changed_embedding_model_skips_similarity():
    old = build_fingerprint(simulate(1), SETTINGS, 't0')
    responses = simulate(2, shift=1.0)
    new = build_fingerprint(responses, {**SETTINGS, 'embeddingModel': 'other/model'}, 't1')
    drift = compare(new, old, responses)
    assert drift['questionsCompared'] == 0 and drift['notes']


def test_holm_correction():
    assert _holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_parse_claims():
    text = '```json\n' + __import__('json').dumps({**{c: False for c in CODES}, 'statedName': ' Claude ',
                                                   'statedCreator': 'null', 'statedCutoff': 'early 2025'}) + '\n```'
    parsed = parse_claims(text)
    assert parsed['statedName'] == 'Claude' and parsed['statedCreator'] is None and parsed['statedCutoff'] == '2025'
    with pytest.raises(AnnotationError):
        parse_claims('{"asserts_ai_status": true}')
    with pytest.raises(AnnotationError):
        parse_claims('not json')
