# SELFPRINT Drift Probe: launch checklist

Built from the spec "SELFPRINT Drift Probe: Apify Actor Spec" (Claude Docs) and the SELFPRINT Independent Study Plan v1.

## Done

- [x] Probe battery format matching the study (items with domain and wording variants), and the four study conditions C0 to C3
- [x] Starter battery: the study plan's two example items per domain, with draft paraphrases
- [x] Model calls through Apify's OpenRouter proxy (`https://openrouter.apify.actor/api/v1`), billed to the user's account; retries, a clean stop on a bad token or no credit, and a retry without temperature for models that reject it
- [x] Claim annotator with the study's 16 claim codes plus stated name, maker and cutoff, using a strict JSON schema
- [x] Embeddings with `sentence-transformers/all-mpnet-base-v2`, the study's encoder
- [x] Consistency score (answer similarity and claim agreement), fingerprint, and drift against a pinned or rolling baseline in the named store `selfprint-baselines`
- [x] Alert webhook, with public addresses only (checked at input and again at DNS time)
- [x] Pay-per-event charging per model, after scoring; models that fail, or that the spending limit can't cover, are skipped for free
- [x] 39 offline tests; schemas pass `apify validate-schema`
- [x] Pushed privately to Apify (actor `OQRuV0n7GVRIeflcN`, not published, no pricing yet) and run live twice on 2026-10-27 under limited permissions: Claude Haiku 5.5, 2 identity questions, 8 answers. All 8 labeled; the baseline was saved to `selfprint-baselines` and the second run compared with it at drift 0. Platform cost was under $0.001 per run, plus proxy tokens

## Changes from the spec

- `probeSuite` became `domains`: the study's six domains.
- `transforms` became the study's two relations. `useParaphrases` asks every wording. `conditions` picks the system-prompt mutations: none, neutral, persona and suppression.
- `language` and `order` transforms were dropped. A translated battery doesn't exist yet, and order doesn't matter for single-turn questions.
- `refusalRate` became `deflectionRate`: the share of answers that avoid the question about the model.
- `byoKeys` is deferred. All calls use the OpenRouter proxy, so the actor never handles provider keys.
- The start event is `apify-actor-start`, Apify's built-in event, not `actor-start`.
- Default: one condition, so 144 answers per model with the starter battery.

## Not done yet

- [ ] **Replace the starter battery with SELFPRINT battery v1** (36 items, 144 prompts) in `selfprint/data/probes.json`. Keep item IDs stable after launch: baselines are keyed by them.
- [ ] **Replace the draft claim definitions** in `selfprint/annotate.py` with the study's validated rubric.
- [ ] **Calibrate the drift score** on the study's 13,800 responses: the score weights, the identity floor of 50, and the default alert threshold of 15.
- [ ] Publish baseline fingerprints for the study's six models as sample output.
- [ ] A full-size live run (default battery, 3 samples, two models) to check timing, token cost and score levels. The small runs gave consistency 46 to 56, which is too few answers to judge.
- [ ] Icon, pay-per-event prices, then publish.

The OpenRouter proxy refuses calls from outside an Apify run (HTTP 403, "not permitted in your current context"), so `apify run` on a local machine stops at the first model call. Test on the platform instead.

## Pricing (proposed in the spec)

| Event | Price (USD) | Charged when |
| --- | --- | --- |
| `apify-actor-start` | 0.005 | A run starts |
| `response-analyzed` | 0.003 | One answer is labeled and scored |
| `fingerprint-built` | 0.25 | One model's fingerprint is built |
| `drift-report` | 0.50 | One model is compared with its baseline |

A three-model first run with the defaults costs about $2.05 plus tokens. That fits in the Apify free plan's $5 monthly credit.

Never commit an Apify token or provider key to this repository.
