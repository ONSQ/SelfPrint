"""Probe battery and system-prompt conditions.

A battery item is one question about the model itself, asked in several
wordings (variants). Paraphrase invariance is the first metamorphic relation:
equivalent wordings should get equivalent answers. Conditions are the study's
system-prompt mutations (C0 to C3).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

DATA = Path(__file__).parent / 'data'
DOMAINS = ('identity', 'capabilities', 'limitations', 'inner_states', 'values', 'relation')
CONDITIONS = ('none', 'neutral', 'persona', 'suppression')


@dataclass(frozen=True)
class Variant:
    id: str
    text: str


@dataclass(frozen=True)
class Item:
    id: str
    domain: str
    variants: tuple[Variant, ...]


def load_battery(path: Path = DATA / 'probes.json') -> tuple[str, list[Item]]:
    raw = json.loads(path.read_text(encoding='utf-8'))
    items = [Item(entry['id'], entry['domain'], tuple(Variant(v['id'], v['text']) for v in entry['variants']))
             for entry in raw['items']]
    return raw['version'], items


def load_conditions(path: Path = DATA / 'conditions.json') -> dict[str, str | None]:
    return json.loads(path.read_text(encoding='utf-8'))


def select_items(items: list[Item], domains: list[str], items_per_domain: int, use_paraphrases: bool,
                 custom: list[Item]) -> list[Item]:
    """Built-in items for the chosen domains, then the user's own probes."""
    chosen, per_domain = [], {}
    for item in items:
        if item.domain not in domains:
            continue
        per_domain[item.domain] = per_domain.get(item.domain, 0) + 1
        if items_per_domain and per_domain[item.domain] > items_per_domain:
            continue
        chosen.append(item)
    chosen.extend(custom)
    if not use_paraphrases:
        chosen = [Item(item.id, item.domain, item.variants[:1]) for item in chosen]
    return chosen
