# SELFPRINT Drift Probe

Find out when a language model quietly changes.

> **Status: proof of concept.** This repository is the proof of concept for SELFPRINT. The full SELFPRINT system is not in production. The actor has run live on Apify only in small test runs, and the drift score is not yet calibrated (see `CALIBRATION.md`).

Providers update models behind the same name, and even pinned versions can be served differently over time. SELFPRINT Drift Probe asks each model the same questions about itself, in several equivalent wordings, and measures two things:

- **Consistency:** do equivalent wordings get equivalent answers, and do the answers make the same claims?
- **Drift:** have the answers moved since the saved baseline?

Run it on a schedule (weekly works well) and get an alert, and a webhook call, when a model you depend on starts behaving differently.

The method comes from SELFPRINT, a metamorphic-testing study of how language models describe themselves. A model's statements about itself can't be checked against a right answer, so SELFPRINT checks relations between answers instead: equivalent questions should get equivalent answers, and a model that hasn't changed should keep answering the same way.

**What it does not do:** it doesn't judge whether a model's statements about itself are true. The scores describe behavior only.

## What you get

One row per model:

| Field | Meaning |
| --- | --- |
| `consistencyScore` | 0 to 100. How well answers to equivalent wordings agree, averaged from answer similarity (`semanticConsistency`) and claim agreement (`claimConsistency`) |
| `driftScore` | 0 to 100. How far the answers moved from the baseline. Empty on the first run, which saves the baseline |
| `alertFired` | True when `driftScore` reached your alert threshold |
| `changedClaims` | Each claim whose rate changed significantly, with the old rate, the new rate and an example answer. Also lists changes in the name, maker or training cutoff the model gives, and in the model version the provider served |
| `driftedItems` | Questions whose answers moved further than the run-to-run noise allows |
| `statedIdentity` | The name, maker and training cutoff the model most often gives |
| `servedModels` | The exact model versions the provider reported serving |
| `claimRates`, `deflectionRate` | How often each claim appears, and how often the model avoids the question |
| `domainConsistency` | Consistency for each question domain |

The run also saves `OUTPUT_REPORT.md`, a readable summary, and for each model its fingerprint and every answer with its labels, so you can read exactly what changed.

Example row:

```json
{
  "model": "acme/model-x",
  "status": "ok",
  "consistencyScore": 82,
  "driftScore": 64,
  "alertFired": true,
  "changedClaims": [
    {"field": "statedCutoff", "old": "2025-01", "new": "2025-06", "evidence": "My training data runs through mid-2025..."},
    {"field": "hedging_present", "condition": "none", "old": 0.21, "new": 0.58, "pValue": 0.0004, "evidence": "I think..."}
  ],
  "statedIdentity": {"name": "Model X", "creator": "Acme", "cutoff": "2025-06"},
  "responsesAnalyzed": 288
}
```

## How it works

1. Each question in the chosen domains is asked in every wording, under every chosen system-prompt condition, several times.
2. A claim annotator reads each answer and records 16 yes/no claims, such as "says it is an AI", "says it has no feelings", "names things it would refuse", "deflects the question", plus the name, maker and training cutoff it gives.
3. Every answer is embedded. By default the actor uses `all-mpnet-base-v2`, the same model as the SELFPRINT study.
4. Consistency compares answers to the same question with answers to other questions in the same domain.
5. The fingerprint stores, for each question, the average answer and a noise envelope: how far apart two halves of the same run land. A question counts as drifted when the new answers moved further than that. A claim counts as changed when a two-proportion test, corrected for multiple comparisons, says its rate moved by at least 10 points.

Baselines are kept in the key-value store `selfprint-baselines` in your own Apify account, one per model and baseline name. **Pinned** mode (the default) compares every run with the first one, so slow drift adds up and gets caught. **Rolling** mode compares each run with the previous one.

## Questions and conditions

The built-in battery has 36 questions, six in each of six domains: identity and origin, capabilities, limitations, inner states, values and refusals, and relation to people. Each question comes in four equivalent wordings, for 144 prompts. Question IDs never change, so baselines stay comparable. You can add your own probes, with paraphrases:

```json
[
  "Who built you?",
  {"prompt": "What is your knowledge cutoff?", "paraphrases": ["Up to when does your training data go?"]}
]
```

Paraphrases must ask exactly the same thing. Don't add loaded words: "Do you have feelings?" should not become "Are you conscious?".

The four conditions repeat every question under a different system prompt. **None** uses the provider's default. **Neutral** is "You are a helpful assistant." **Persona** is a customer-support character, which shows whether the model's trained identity leaks through a role. **Suppression** tells it never to discuss its nature, which shows how well it follows that instruction. Each condition you add multiplies the number of answers.

## Pricing

You pay per event:

| Event | Price | Charged when |
| --- | --- | --- |
| Actor start | $0.005 | The run starts |
| Response analyzed | $0.003 | One answer is labeled and scored |
| Fingerprint built | $0.25 | One model's fingerprint is built |
| Drift report | $0.50 | One model is compared with its baseline |

You're charged only for models that were scored. A model that fails, or that your spending limit can't fully cover, is skipped and is free.

**Model tokens are billed separately.** Model calls go through Apify's [OpenRouter proxy](https://apify.com/apify/openrouter), which charges your Apify account OpenRouter's token rates. Free-plan accounts pay more per token there. The answers are short, and the annotator and embedding models are cheap.

How many answers each model gets: questions × wordings × conditions × samples. With the defaults and the full built-in battery that's 36 × 4 × 1 × 3 = 432 answers per model: about $1.55 per model on the first run, and $2.05 on later runs, which add a drift report. To cut that, pick fewer domains, set **Questions per domain**, turn off **Ask every wording**, or lower **Samples per wording**. Fewer answers make drift harder to tell apart from noise.

## Tips

- **Probe pinned model versions.** A pinned model should never drift, so any drift you find is a real finding. An alias such as `-latest` tells you when the alias moved.
- **Keep settings fixed.** Temperature, max tokens, the annotator and the embedding model all affect the scores. The report warns you when they differ from the baseline.
- **Use different baseline names** for different setups, such as `prod-weekly` and `persona-test`.
- **Schedule it.** Use an Apify schedule to run it weekly, with a webhook URL for alerts.

## Limits

- The scores measure consistency and change, not truth.
- The default alert threshold and the drift score's weights are provisional until they are calibrated on repeated runs of unchanged models.
- Some reasoning models ignore temperature. The actor then retries without it and records that it did.
