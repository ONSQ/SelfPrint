"""Alert delivery. The URL was checked at input time; the resolver re-checks every DNS answer."""
from __future__ import annotations

import ipaddress

import aiohttp
from aiohttp.resolver import DefaultResolver


class PublicOnlyResolver(DefaultResolver):
    async def resolve(self, host, port=0, family=0):
        records = await super().resolve(host, port, family)
        for record in records:
            if not ipaddress.ip_address(record['host']).is_global:
                raise OSError('Webhook host resolves to a non-public address')
        return records


async def post_alert(url: str, payload: dict) -> str | None:
    """Send the alert. Returns an error message, or None when the webhook accepted it."""
    connector = aiohttp.TCPConnector(resolver=PublicOnlyResolver())
    try:
        async with aiohttp.ClientSession(connector=connector, timeout=aiohttp.ClientTimeout(total=20)) as session:
            async with session.post(url, json=payload, allow_redirects=False) as resp:
                if resp.status >= 300:
                    return f'Webhook answered HTTP {resp.status}'
    except (aiohttp.ClientError, OSError, TimeoutError) as exc:
        return f'Webhook failed: {type(exc).__name__}: {exc}'[:300]
    return None
