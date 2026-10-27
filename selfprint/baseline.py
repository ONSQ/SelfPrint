"""Baselines live in a named key-value store in the user's account, one record per model.

Limited-permission Actors may create storages and read them again in later
runs, so no extra permission is needed.
"""
from __future__ import annotations

import hashlib
import re

STORE_NAME = 'selfprint-baselines'


def record_key(prefix: str, model: str) -> str:
    """Key-value store keys allow only a few characters, so model IDs are slugged plus a short hash."""
    slug = re.sub(r'[^A-Za-z0-9._-]', '_', model)[:120]
    digest = hashlib.sha256(model.encode()).hexdigest()[:8]
    return f'{prefix}--{slug}-{digest}'


async def load(store, prefix: str, model: str) -> dict | None:
    value = await store.get_value(record_key(prefix, model))
    return value if isinstance(value, dict) and value.get('groups') else None


async def save(store, prefix: str, model: str, fingerprint: dict) -> None:
    await store.set_value(record_key(prefix, model), fingerprint)
