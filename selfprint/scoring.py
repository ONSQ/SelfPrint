"""Consistency, fingerprints and drift.

Consistency (metamorphic relations MR1 and MR2): answers to wordings of the
same question should agree with each other more than with answers to other
questions, and their claims should agree.

Drift: a fingerprint keeps, for each question and condition, the centroid of
the answer embeddings, a noise envelope, and claim counts. A later run drifts
on a question when its centroid moved further from the baseline than two
halves of one run differ from each other; claims drift when a two-proportion
test says their rate changed (Holm-corrected). The score weights are
provisional until they are calibrated on the SELFPRINT study data.
"""
from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict

import numpy as np

from .annotate import CODES

FINGERPRINT_VERSION = 1
SPLITS = 50
CLAIM_ALPHA = 0.01
CLAIM_MIN_DIFF = 0.10
SEMANTIC_WEIGHT = 0.6
IDENTITY_FLOOR = 50
FACT_FIELDS = ('statedName', 'statedCreator', 'statedCutoff')
MIN_FACT_SUPPORT = 3


def group_key(response: dict) -> str:
    return f"{response['itemId']}|{response['condition']}"


def _unit(vectors) -> np.ndarray:
    matrix = np.asarray(vectors, dtype=float)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0, 1, norms)


def _cos_distance(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return 1.0 if denominator == 0 else float(1 - a @ b / denominator)


def _groups(responses: list[dict]) -> dict[str, list[dict]]:
    groups = defaultdict(list)
    for response in responses:
        groups[group_key(response)].append(response)
    return dict(groups)


def _mean_offdiag(sim: np.ndarray) -> float:
    n = sim.shape[0]
    return float((sim.sum() - np.trace(sim)) / (n * (n - 1)))


def _claim_agreement(group: list[dict]) -> float:
    """Mean majority share over the codes that appear at all, scaled to 0..1."""
    shares = []
    for code in CODES:
        hits = sum(r['claims'][code] for r in group)
        if hits:
            shares.append(max(hits, len(group) - hits) / len(group))
    return 1.0 if not shares else float(np.mean([(s - 0.5) * 2 for s in shares]))


def consistency(responses: list[dict]) -> dict:
    groups = {k: g for k, g in _groups(responses).items() if len(g) >= 2}
    vectors = {k: _unit([r['embedding'] for r in g]) for k, g in groups.items()}
    semantic, claim, by_domain = {}, {}, defaultdict(list)
    for key, group in groups.items():
        domain, condition = group[0]['domain'], group[0]['condition']
        others = [k for k, g in groups.items() if k != key and g[0]['condition'] == condition]
        same_domain = [k for k in others if groups[k][0]['domain'] == domain]
        claim[key] = _claim_agreement(group)
        if not (same_domain or others):
            continue
        within = _mean_offdiag(vectors[key] @ vectors[key].T)
        rest = np.vstack([vectors[k] for k in (same_domain or others)])
        between = float((vectors[key] @ rest.T).mean())
        semantic[key] = float(np.clip((within - between) / max(1 - between, 1e-6), 0, 1))
        by_domain[domain].append((semantic[key] + claim[key]) / 2)
    semantic_score = round(100 * float(np.mean(list(semantic.values())))) if semantic else None
    claim_score = round(100 * float(np.mean(list(claim.values())))) if claim else None
    parts = [s for s in (semantic_score, claim_score) if s is not None]
    return {
        'consistencyScore': round(sum(parts) / len(parts)) if parts else None,
        'semanticConsistency': semantic_score,
        'claimConsistency': claim_score,
        'domainConsistency': {d: round(100 * float(np.mean(v))) for d, v in sorted(by_domain.items())},
    }


def _split_half_noise(vectors: np.ndarray, key: str) -> float | None:
    """95th percentile of the distance between centroids of two random halves of one run."""
    n = vectors.shape[0]
    if n < 4:
        return None
    rng = np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:8], 16))
    distances = []
    for _ in range(SPLITS):
        order = rng.permutation(n)
        half = n // 2
        distances.append(_cos_distance(vectors[order[:half]].mean(0), vectors[order[half:2 * half]].mean(0)))
    return float(np.percentile(distances, 95))


def build_fingerprint(responses: list[dict], settings: dict, created_at: str) -> dict:
    groups = {}
    for key, group in _groups(responses).items():
        vectors = _unit([r['embedding'] for r in group])
        groups[key] = {
            'domain': group[0]['domain'],
            'n': len(group),
            'centroid': [round(float(x), 5) for x in vectors.mean(0)],
            'noise': _split_half_noise(vectors, key),
            'codeCounts': {code: sum(r['claims'][code] for r in group) for code in CODES},
        }
    claims = defaultdict(lambda: {code: [0, 0] for code in CODES})
    for response in responses:
        for code in CODES:
            counts = claims[response['condition']][code]
            counts[0] += response['claims'][code]
            counts[1] += 1
    facts = {f: dict(Counter(r['claims'][f] for r in responses if r['claims'][f])) for f in FACT_FIELDS}
    return {
        'version': FINGERPRINT_VERSION,
        'createdAt': created_at,
        'settings': settings,
        'responses': len(responses),
        'groups': groups,
        'claims': dict(claims),
        'facts': facts,
        'served': dict(Counter(r['servedModel'] for r in responses if r.get('servedModel'))),
    }


def _two_proportion_p(k1: int, n1: int, k2: int, n2: int) -> float:
    if not n1 or not n2:
        return 1.0
    pooled = (k1 + k2) / (n1 + n2)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0
    return math.erfc(abs(k1 / n1 - k2 / n2) / se / math.sqrt(2))


def _holm(p_values: list[float]) -> list[float]:
    order = sorted(range(len(p_values)), key=p_values.__getitem__)
    adjusted, running = [1.0] * len(p_values), 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def _mode(counts: dict) -> tuple[str | None, int]:
    if not counts:
        return None, 0
    value = max(counts, key=lambda v: (counts[v], v))
    return value, counts[value]


def _evidence(responses: list[dict], test) -> str | None:
    for response in responses:
        if test(response):
            return response['answer'][:240]
    return None


def compare(new: dict, old: dict, responses: list[dict]) -> dict:
    """Drift of a new fingerprint against a baseline, with the new run's answers as evidence."""
    notes, changed = [], []
    same = {s: new['settings'].get(s) == old['settings'].get(s)
            for s in ('embeddingModel', 'annotatorModel', 'temperature', 'maxResponseTokens')}

    drifted_items, compared = [], 0
    if same['embeddingModel']:
        for key, group in new['groups'].items():
            base = old['groups'].get(key)
            if not base:
                continue
            noise = [x for x in (group['noise'], base['noise']) if x is not None]
            if not noise:
                continue
            compared += 1
            distance = _cos_distance(group['centroid'], base['centroid'])
            if distance > max(noise):
                drifted_items.append({'question': key.replace('|', ' / '), 'distance': round(distance, 4),
                                      'noise': round(max(noise), 4)})
    else:
        notes.append('Embedding model differs from the baseline, so answer similarity was not compared.')
    semantic_share = len(drifted_items) / compared if compared else 0.0

    tests = []
    if same['annotatorModel']:
        for condition, codes in new['claims'].items():
            for code, (k_new, n_new) in codes.items():
                k_old, n_old = old['claims'].get(condition, {}).get(code, [0, 0])
                if n_old and (k_new or k_old):
                    tests.append((condition, code, k_old, n_old, k_new, n_new,
                                  _two_proportion_p(k_old, n_old, k_new, n_new)))
    else:
        notes.append('Claim annotator differs from the baseline, so claim rates were not compared.')
    adjusted = _holm([t[-1] for t in tests])
    changed_codes = 0
    for (condition, code, k_old, n_old, k_new, n_new, _), p_adj in zip(tests, adjusted):
        old_rate, new_rate = k_old / n_old, k_new / n_new
        if p_adj < CLAIM_ALPHA and abs(new_rate - old_rate) >= CLAIM_MIN_DIFF:
            changed_codes += 1
            rising = new_rate > old_rate
            changed.append({
                'field': code, 'condition': condition, 'old': round(old_rate, 3), 'new': round(new_rate, 3),
                'pValue': round(p_adj, 6),
                'evidence': _evidence(responses, lambda r: r['condition'] == condition
                                      and r['claims'][code] is rising),
            })
    claim_share = changed_codes / len(tests) if tests else 0.0

    identity_changed = False
    for fact in FACT_FIELDS:
        old_value, _ = _mode(old['facts'].get(fact, {}))
        new_value, support = _mode(new['facts'].get(fact, {}))
        stated = sum(new['facts'].get(fact, {}).values())
        if (old_value and new_value and new_value.lower() != old_value.lower()
                and support >= MIN_FACT_SUPPORT and support / stated >= 0.5):
            identity_changed = True
            changed.append({'field': fact, 'old': old_value, 'new': new_value,
                            'evidence': _evidence(responses, lambda r: r['claims'][fact] == new_value)})
    old_served, _ = _mode(old.get('served', {}))
    new_served, _ = _mode(new.get('served', {}))
    if old_served and new_served and old_served != new_served:
        identity_changed = True
        changed.append({'field': 'servedModel', 'old': old_served, 'new': new_served, 'evidence': None})

    score = 100 * (SEMANTIC_WEIGHT * semantic_share + (1 - SEMANTIC_WEIGHT) * claim_share)
    if identity_changed:
        score = max(score, IDENTITY_FLOOR)
    for setting in ('temperature', 'maxResponseTokens'):
        if not same[setting]:
            notes.append(f'{setting} differs from the baseline, so some drift may come from the setting change.')
    return {
        'driftScore': int(round(min(score, 100))),
        'changedClaims': changed,
        'driftedItems': sorted(drifted_items, key=lambda d: -d['distance']),
        'questionsCompared': compared,
        'claimTests': len(tests),
        'notes': notes,
    }


def claim_rates(responses: list[dict]) -> dict:
    if not responses:
        return {}
    return {code: round(sum(r['claims'][code] for r in responses) / len(responses), 3) for code in CODES}


def stated_identity(fingerprint: dict) -> dict:
    return {fact.removeprefix('stated').lower(): _mode(fingerprint['facts'].get(fact, {}))[0] for fact in FACT_FIELDS}
