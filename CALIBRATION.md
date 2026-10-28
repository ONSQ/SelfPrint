# Calibration plan

Nothing here has been run. Every run costs money, so each stage needs a go-ahead first.

## What gets calibrated

1. **The default alert threshold (now 15).** Run the same pinned model several times and look at the drift scores between those runs. Nothing changed, so every one of them is a false alarm if it crosses the threshold. Target: the threshold sits above the 99th percentile of these scores, so a weekly schedule raises a false alert less than about once in two years.
2. **Detection.** Compare a model with its predecessor version, which stands in for a silent provider update. The served-model check would catch a real version swap anyway and raise the score to the floor of 50. So detection is judged with that check switched off: on answer similarity and claim changes alone, the predecessor should score well above the threshold.
3. **The weights (now 0.6 similarity, 0.4 claims) and the identity floor of 50.** Keep whichever weighting best separates the no-change scores from the version-swap scores.

All runs use the actor's defaults, because the threshold only holds for the settings it was measured at: the full battery (36 questions, 4 wordings), condition none, 3 samples, temperature 0.7, 400 tokens. That is 432 answers per run.

## Runs

| Stage | Model | Runs | Purpose |
| --- | --- | --- | --- |
| A | `anthropic/claude-haiku-5.5` | 3, a day or more apart | No-change scores |
| A | `openai/gpt-6-luna` | 3, a day or more apart | No-change scores |
| A | `qwen/qwen3.5-9b` | 3, a day or more apart | No-change scores, open-weight family as in the study plan |
| B | `openai/gpt-5.6-luna` | 1 | Predecessor of GPT-6 Luna |
| B | `anthropic/claude-haiku-4.5` | 1 | Predecessor of Claude Haiku 5.5 |

The analysis runs offline and costs nothing:

- Three runs give 3 real no-change pairs per model.
- Pooling the 9 samples of each wording across the three runs gives hundreds more no-change pairs. Each pair draws two disjoint sets of 3 samples.
- Each Stage B run is compared with its successor's Stage A fingerprints.
- Answers are re-embedded locally with the same `all-mpnet-base-v2` model.
- Each saved answer now records its token use, so real cost per run is measured, not estimated.

## Cost

Token cost per run, from current OpenRouter prices and answer sizes measured on 2026-10-27. Answers and annotations are capped at 400 output tokens, which bounds the maximum. Apify compute is under $0.01 per run. When the actor runs on Apify, the proxy charges free-plan accounts 10 times the OpenRouter rate.

| Model | OpenRouter rate | Apify free plan (10x) |
| --- | --- | --- |
| Claude Haiku 5.5 | $0.15 to $0.28 | $1.50 to $2.80 |
| GPT-6 Luna | $0.15 to $0.28 | $1.50 to $2.80 |
| Qwen3.5 9B | $0.12 to $0.22 | $1.20 to $2.20 |
| GPT-5.6 Luna | $0.22 to $0.35 | $2.20 to $3.50 |
| Claude Haiku 4.5 | $0.64 to $1.02 | $6.40 to $10.20 |
| **Stage A (9 runs)** | **$1.25 to $2.35** | **$12 to $24** |
| **Stage B (2 runs)** | **$0.85 to $1.35** | **$9 to $14** |

The Apify account is on the free plan: $5 of usage per cycle, $0.10 used in the cycle that ends 2026-11-24. That covers about two full runs, not the plan.

## Ways to pay for it

1. **Your own OpenRouter key, run from this computer.** About $2 to $4 for both stages, at OpenRouter's rates. I'd add `scripts/calibrate.py`, which runs the same code against `https://openrouter.ai/api/v1` with a key you set yourself as the environment variable `OPENROUTER_API_KEY`. The key is never written to a file or committed.
2. **A paid Apify plan.** The proxy charges paid plans OpenRouter's rate, so the same runs cost about $2 to $4, plus the plan fee. The actor runs exactly as customers run it.
3. **A pilot inside the free credit.** Two half-size runs of Claude Haiku 5.5 (three questions per domain, 216 answers each), about $1.50 to $2.80 in total. This gives a first read on run-to-run noise, but the threshold won't carry over exactly to full-size runs.
