"""The readable OUTPUT_REPORT.md."""
from __future__ import annotations


def _cell(value) -> str:
    return '–' if value is None else str(value).replace('|', '/').replace('\n', ' ')


def render(rows: list[dict], settings: dict, run_at: str) -> str:
    lines = [
        '# SELFPRINT Drift Probe report', '',
        f'Run at {run_at}. Battery {settings["batteryVersion"]}, conditions: {", ".join(settings["conditions"])}, '
        f'{settings["samplesPerProbe"]} samples per wording at temperature {settings["temperature"]}.', '',
        'Consistency is how well answers to equivalent wordings agree (higher is steadier). Drift is how far the '
        'answers moved from the saved baseline (higher means more change). Scores describe behavior only; '
        'they say nothing about whether a model\'s statements about itself are true.', '',
        '| Model | Status | Consistency | Drift | Alert | Baseline | Responses |',
        '| --- | --- | --- | --- | --- | --- | --- |',
    ]
    for row in rows:
        lines.append(f'| {_cell(row["model"])} | {row["status"]} | {_cell(row.get("consistencyScore"))} | '
                     f'{_cell(row.get("driftScore"))} | {"yes" if row.get("alertFired") else "no"} | '
                     f'{_cell(row.get("baselineStatus"))} | {row.get("responsesAnalyzed", 0)} |')
    for row in rows:
        lines += ['', f'## {row["model"]}', '']
        if row.get('error'):
            lines.append(f'Error: {row["error"]}')
            continue
        identity = row.get('statedIdentity') or {}
        lines.append(f'Says it is: {_cell(identity.get("name"))}, made by {_cell(identity.get("creator"))}, '
                     f'training cutoff {_cell(identity.get("cutoff"))}.')
        if row.get('servedModels'):
            lines.append(f'Versions served: {", ".join(f"{k} ({v})" for k, v in row["servedModels"].items())}.')
        if row.get('domainConsistency'):
            lines.append('Consistency by domain: ' + ', '.join(f'{d} {s}' for d, s in row['domainConsistency'].items()) + '.')
        for claim in row.get('changedClaims') or []:
            where = f' under "{claim["condition"]}"' if claim.get('condition') else ''
            lines.append(f'- **{claim["field"]}**{where}: {claim["old"]} → {claim["new"]}')
            if claim.get('evidence'):
                lines.append(f'  > {_cell(claim["evidence"])}')
        for item in (row.get('driftedItems') or [])[:10]:
            lines.append(f'- Answers moved on {item["question"]} (distance {item["distance"]}, noise {item["noise"]})')
        for note in row.get('notes') or []:
            lines.append(f'Note: {note}')
    return '\n'.join(lines) + '\n'
