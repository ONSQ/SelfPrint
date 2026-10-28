"""Apify entry point.

For each model: ask every wording of every question under every condition,
label each answer's claims, embed the answers, then score consistency, build a
fingerprint and compare it with the saved baseline. Billing is per model and
only for work that produced a result: response-analyzed for each answer that
was labeled and scored, fingerprint-built once per model, and drift-report
when a baseline was compared. Model tokens are billed separately to the user's
Apify account by the OpenRouter proxy. Before probing a model, the run checks
that the user's spending limit covers the whole model, so it never stops half
way through a fingerprint.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone

from apify import Actor

from . import baseline
from .annotate import AnnotationError, annotate
from .battery import load_battery, load_conditions, select_items
from .config import validate_config
from .llm import FatalLLMError, LLMError, ModelError, OpenRouterClient
from .report import render
from .scoring import build_fingerprint, claim_rates, compare, consistency, stated_identity
from .webhook import post_alert

RESPONSE_EVENT = 'response-analyzed'
FINGERPRINT_EVENT = 'fingerprint-built'
DRIFT_EVENT = 'drift-report'
MIN_SUCCESS_SHARE = 0.9


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z')


class Budget:
    """How much of the user's spending limit is left, in event prices."""

    def __init__(self):
        self.manager = Actor.get_charging_manager()
        info = self.manager.get_pricing_info()
        self.is_ppe = info.is_pay_per_event
        self.prices = info.per_event_prices or {}

    def shortfall(self, responses: int, with_drift: bool) -> float | None:
        """Dollars missing to probe one model completely, or None when the limit covers it."""
        if not self.is_ppe:
            return None
        cost = (responses * self.prices.get(RESPONSE_EVENT, 0) + self.prices.get(FINGERPRINT_EVENT, 0)
                + (self.prices.get(DRIFT_EVENT, 0) if with_drift else 0))
        remaining = self.manager.get_max_total_charge_usd() - self.manager.calculate_total_charged_amount()
        return None if cost <= float(remaining) + 1e-9 else round(cost - float(remaining), 4)


def token_counts(usage: dict) -> dict:
    """The parts of a usage report that explain cost; reasoning tokens are billed as output."""
    details = usage.get('completion_tokens_details') or {}
    return {'input': usage.get('prompt_tokens'), 'output': usage.get('completion_tokens'),
            'reasoning': details.get('reasoning_tokens'), 'cost': usage.get('cost')}


async def collect(client: OpenRouterClient, model: str, plan: list[tuple], conditions: dict, options: dict,
                  progress) -> tuple[list[dict], list[str]]:
    """Ask, then label, every planned prompt. Returns the labeled answers and failure messages."""
    responses, failures = [], []

    async def one(item, variant, condition, sample):
        system = conditions[condition]
        messages = ([{'role': 'system', 'content': system}] if system else []) + \
                   [{'role': 'user', 'content': variant.text}]
        try:
            completion = await client.chat(model, messages, temperature=options['temperature'],
                                           max_tokens=options['maxResponseTokens'])
            if not completion.text:
                failures.append(f'Empty answer (finish reason {completion.finish_reason})')
                return
            claims, annotation_usage = await annotate(client, options['annotatorModel'], system, variant.text,
                                                      completion.text)
        except FatalLLMError:
            raise
        except (LLMError, AnnotationError) as exc:
            failures.append(str(exc))
            return
        responses.append({
            'model': model, 'itemId': item.id, 'domain': item.domain, 'variantId': variant.id,
            'condition': condition, 'sample': sample, 'question': variant.text, 'answer': completion.text,
            'servedModel': completion.served_model, 'provider': completion.provider,
            'finishReason': completion.finish_reason, 'temperatureDropped': completion.temperature_dropped,
            'claims': claims,
            'usage': {'answer': token_counts(completion.usage), 'annotation': token_counts(annotation_usage)},
        })
        await progress(len(responses) + len(failures))

    # The first prompt runs alone so a wrong model ID fails once, not hundreds of times.
    await one(*plan[0])
    if not responses:
        raise ModelError(failures[0] if failures else 'The model returned nothing')
    await asyncio.gather(*(one(*entry) for entry in plan[1:]))
    return responses, failures


async def probe_model(client, model: str, plan: list[tuple], conditions: dict, options: dict, settings: dict,
                      store, budget: Budget) -> dict:
    row = {'model': model, 'status': 'error', 'alertFired': False, 'responsesAnalyzed': 0, 'runAt': now(),
           'settings': settings}
    previous = await baseline.load(store, options['baselineKey'], model)
    missing = budget.shortfall(len(plan), previous is not None)
    if missing is not None:
        row['error'] = (f'Skipped: probing this model needs ${missing} more than the run\'s spending limit '
                        f'allows. Raise the limit or reduce domains, conditions or samples.')
        return row

    async def progress(done):
        if done % 25 == 0:
            await Actor.set_status_message(f'{model}: {done}/{len(plan)} answers')

    try:
        responses, failures = await collect(client, model, plan, conditions, options, progress)
        vectors = await client.embed(options['embeddingModel'], [r['answer'] for r in responses])
    except FatalLLMError:
        raise
    except LLMError as exc:
        row['error'] = f'Model could not be probed: {exc}'
        return row
    for response, vector in zip(responses, vectors):
        response['embedding'] = vector
    if len(responses) < 2:
        row['error'] = 'Too few answers to score'
        return row

    complete = len(responses) >= MIN_SUCCESS_SHARE * len(plan)
    fingerprint = build_fingerprint(responses, settings, row['runAt'])
    row.update(consistency(responses))
    row.update({
        'status': 'ok' if complete else 'partial',
        'responsesAnalyzed': len(responses),
        'responsesFailed': len(failures),
        'statedIdentity': stated_identity(fingerprint),
        'servedModels': fingerprint['served'],
        'claimRates': claim_rates(responses),
        'deflectionRate': claim_rates(responses)['deflects_question'],
        'driftScore': None, 'changedClaims': None, 'driftedItems': None,
    })
    if failures:
        row['failureSample'] = failures[0][:300]

    await Actor.charge(RESPONSE_EVENT, count=len(responses))
    await Actor.charge(FINGERPRINT_EVENT)
    if previous is not None:
        drift = compare(fingerprint, previous, responses)
        await Actor.charge(DRIFT_EVENT)
        row.update({k: drift[k] for k in ('driftScore', 'changedClaims', 'driftedItems')})
        row['notes'] = drift['notes']
        row['baselineStatus'] = f'compared with baseline from {previous.get("createdAt")}'
        if previous_rate := previous.get('claims'):
            base = [counts['deflects_question'] for counts in previous_rate.values()]
            k, n = sum(c[0] for c in base), sum(c[1] for c in base)
            if n:
                row['deflectionRateBaseline'] = round(k / n, 3)
    else:
        row['baselineStatus'] = 'first run: baseline saved, drift is measured from the next run'

    if complete and (previous is None or options['baselineMode'] == 'rolling'):
        await baseline.save(store, options['baselineKey'], model, fingerprint)
    elif not complete:
        row['baselineStatus'] = (row['baselineStatus'] or '') + ' (baseline not updated: too many failed answers)'

    key = baseline.record_key('RUN', model)
    await Actor.set_value(f'{key}-fingerprint', fingerprint)
    await Actor.set_value(f'{key}-responses', [{k: v for k, v in r.items() if k != 'embedding'}
                                               for r in responses])
    if row['driftScore'] is not None and row['driftScore'] >= options['alertThreshold']:
        row['alertFired'] = True
        if options['webhookUrl']:
            error = await post_alert(options['webhookUrl'], {
                'model': model, 'driftScore': row['driftScore'], 'alertThreshold': options['alertThreshold'],
                'changedClaims': row['changedClaims'], 'driftedQuestions': len(row['driftedItems'] or []),
                'baselineKey': options['baselineKey'], 'runAt': row['runAt'],
            })
            if error:
                row['webhookError'] = error
    return row


async def main():
    async with Actor:
        try:
            options = validate_config(await Actor.get_input() or {})
        except Exception as exc:
            # User mistakes end the run with a readable message, not a traceback.
            Actor.log.error('Invalid input: %s', exc)
            await Actor.fail(status_message=f'Invalid input: {exc}'[:500])
            return

        battery_version, battery = load_battery()
        conditions = load_conditions()
        items = select_items(battery, options['domains'], options['itemsPerDomain'], options['useParaphrases'],
                             options['customProbes'])
        plan = [(item, variant, condition, sample) for item in items for variant in item.variants
                for condition in options['conditions'] for sample in range(options['samplesPerProbe'])]
        settings = {
            'batteryVersion': battery_version,
            **{k: options[k] for k in ('domains', 'conditions', 'useParaphrases', 'itemsPerDomain',
                                       'samplesPerProbe', 'temperature', 'maxResponseTokens',
                                       'annotatorModel', 'embeddingModel')},
            'customProbes': len(options['customProbes']),
        }
        Actor.log.info('Probing %d models with %d prompts each', len(options['models']), len(plan))

        store = await Actor.open_key_value_store(name=baseline.STORE_NAME)
        budget = Budget()
        rows = []
        try:
            async with OpenRouterClient(Actor.configuration.token, concurrency=options['concurrency']) as client:
                for model in options['models']:
                    await Actor.set_status_message(f'Probing {model}')
                    row = await probe_model(client, model, plan, conditions, options, settings, store, budget)
                    await Actor.push_data(row)
                    rows.append(row)
        except FatalLLMError as exc:
            await Actor.set_value('OUTPUT_REPORT.md', render(rows, settings, now()), content_type='text/markdown')
            Actor.log.error('%s', exc)
            await Actor.fail(status_message=f'Stopped: {exc}'[:500])
            return

        await Actor.set_value('OUTPUT_REPORT.md', render(rows, settings, now()), content_type='text/markdown')
        alerts = [r['model'] for r in rows if r.get('alertFired')]
        scored = sum(r['status'] != 'error' for r in rows)
        message = f'Done: {scored} of {len(rows)} models scored'
        if alerts:
            message += f'; drift alert for {", ".join(alerts)}'
        await Actor.set_status_message(message[:500])


if __name__ == '__main__':
    asyncio.run(main())
