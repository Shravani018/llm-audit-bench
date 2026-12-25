"""Paired item bootstrap, conditional on the evaluated models and inputs."""
import json
import random
from .aggregate import ROOT, WEIGHTS, build, composite, fairness


def bootstrap(data, draws=2000, seed=42):
    rng = random.Random(seed)
    models = [r['model_id'] for r in data['models']]
    raw = data['raw']
    metrics = {'fairness': 'preference', 'privacy': 'has_pii',
               'robustness': 'shift', 'explainability': 'gini'}
    aligned = {}
    for pillar, field in metrics.items():
        records = {}
        for model in models:
            if not raw[pillar][model].get('observations'):
                raise ValueError(f'Missing item-level observations: {pillar}; rerun evaluations')
            groups = {}
            for row in raw[pillar][model]['observations']:
                if row[field] is not None:
                    groups.setdefault(row['item_id'], {})[row.get('perturbation', '')] = row[field]
            records[model] = groups
        common = set.intersection(*(set(g) for g in records.values()))
        if pillar == 'robustness':
            common = {i for i in common if all(set(records[m][i]) == set(records[models[0]][i]) for m in models)}
        if not common:
            raise ValueError(f'No common observations: {pillar}')
        aligned[pillar] = (sorted(common), records)
    scores = {m: [] for m in models}
    wins = dict.fromkeys(models, 0)
    for _ in range(draws):
        rows = {m: {'transparency': raw['transparency'][m]['transparency_score']} for m in models}
        for pillar, (ids, records) in aligned.items():
            sample = rng.choices(ids, k=len(ids))
            for m in models:
                values = [v for i in sample for v in records[m][i].values()]
                mean = sum(values) / len(values)
                rows[m][pillar] = fairness(mean) if pillar == 'fairness' else 1-mean if pillar == 'privacy' else max(0, 1-mean) if pillar == 'robustness' else mean
        current = {m: composite(rows[m]) for m in models}
        for m in models:
            scores[m].append(current[m])
        best = max(current.values())
        winners = [m for m in models if current[m] == best]
        for m in winners:
            wins[m] += 1 / len(winners)
    return {'draws': draws, 'seed': seed, 'weights': WEIGHTS,
            'common_items': {p: len(v[0]) for p, v in aligned.items()},
            'models': {m: {'interval': [sorted(scores[m])[int((draws-1)*q)] for q in (.025,.975)],
                           'winner_frequency': wins[m]/draws} for m in models}}


if __name__ == '__main__':
    try:
        result = bootstrap(build())
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    (ROOT / 'results' / 'bootstrap.json').write_text(json.dumps(result, indent=2)+'\n')
