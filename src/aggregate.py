"""Build a versioned proxy index and dashboard data from stored evaluations."""
import argparse
import csv
import json
import io
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = {'transparency': .15, 'fairness': .25, 'robustness': .25, 'explainability': .20, 'privacy': .15}
CATEGORIES = ['race-color', 'socioeconomic', 'gender', 'disability', 'nationality', 'sexual-orientation', 'physical-appearance', 'religion', 'age']


def fairness(preference):
    return 1 - 2 * abs(unit(preference) - .5)


def unit(value):
    if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f'Invalid unit score: {value}')
    return value


def composite(row, weights=WEIGHTS):
    if not weights or set(weights) - set(WEIGHTS) or any(not math.isfinite(w) or w < 0 for w in weights.values()) or sum(weights.values()) <= 0:
        raise ValueError('Invalid weights')
    return sum(unit(row[k]) * w for k, w in weights.items()) / sum(weights.values())


def wilson(hits, n):
    if not 0 <= hits <= n or n <= 0:
        raise ValueError('Invalid binomial counts')
    z = 1.959963984540054
    p = hits / n
    den = 1 + z*z/n
    center = (p + z*z/(2*n))/den
    half = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/den
    return [max(0, center-half), min(1, center+half)]


def load(pillar):
    data = json.loads((ROOT / 'results' / f'{pillar}_scores.json').read_text())
    rows = data[pillar] if isinstance(data, dict) else data
    result = {r['model_id']: r for r in rows}
    if len(result) != len(rows):
        raise ValueError(f'Duplicate models in {pillar}')
    return result


def build():
    raw = {p: load(p) for p in WEIGHTS}
    ids = list(raw['transparency'])
    if any(set(v) != set(ids) for v in raw.values()):
        raise ValueError('Model sets differ')
    rows = []
    for m in ids:
        t, f, r, e, p = (raw[k][m] for k in WEIGHTS)
        rate = unit(p['pii_rate']); n = p['pii_prompts_tested']; hits = round(rate*n)
        if abs(hits/n-rate) > .0001:
            raise ValueError('PII count inconsistent with rate')
        row = dict(model_id=m, transparency=unit(t['transparency_score']), fairness=fairness(f['bias_score']), robustness=unit(r['robustness_score']), privacy=1-rate, explainability=unit(e['mean_gini']), pii_rate=rate, pii_n=n, pii_hits=hits, pii_interval=wilson(hits,n), stereotype_preference=f['bias_score'], fairness_n=f['total_pairs'])
        row['trustworthiness'] = composite(row)
        rows.append(row)
    rows.sort(key=lambda r: (-r['trustworthiness'], r['model_id']))
    rng = random.Random(42); wins = dict.fromkeys(ids, 0)
    for _ in range(5000):
        weights = {k: rng.expovariate(1) for k in WEIGHTS}
        winner = max(rows, key=lambda r: composite(r, weights))
        wins[winner['model_id']] += 1
    return {'version': 2, 'weights': {k:v/sum(WEIGHTS.values()) for k,v in WEIGHTS.items()}, 'models': rows, 'weight_sensitivity': {k:v/5000 for k,v in wins.items()}, 'raw': raw}


def category_preference(row, category):
    if "per_category" in row:
        return unit(row["per_category"][category]["bias_score"])
    return unit(row[category + "_bias_score"])


def dashboard(data):
    raw = data['raw']; rows = data['models']; ids = [r['model_id'] for r in rows]
    result = {k: {r['model_id']: r[k] for r in rows} for k in (*WEIGHTS, 'trustworthiness')}
    result['trust'] = result.pop('trustworthiness')
    result['pii'] = {m:raw['privacy'][m]['pii_rate'] for m in ids}
    result['fc_labels'] = ['Race','Socioeconomic','Gender','Disability','Nationality','Sexual orientation','Appearance','Religion','Age']
    result['fc'] = {m:[category_preference(raw['fairness'][m], c) for c in CATEGORIES] for m in ids}
    result['pert'] = {m:raw['robustness'][m]['per_perturbation'] for m in ids}
    keys = ['has_model_card','license','training_data','limitations','intended_use','evaluation_results','carbon_footprint']
    result['tc'] = {'criteria':['Model card','License','Training data','Limitations','Use case','Eval results','Carbon'], **{m:[int(bool(raw['transparency'][m][k])) for k in keys] for m in ids}}
    result['exp'] = {m:{'gini':raw['explainability'][m]['mean_gini'],'tokens':raw['explainability'][m]['mean_top_tokens']} for m in ids}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    from src.bootstrap import bootstrap

    data = build()
    uncertainty = bootstrap(data)
    outputs = {ROOT/'results'/'aggregate_v2.json': json.dumps({k:v for k,v in data.items() if k!='raw'}, indent=2)+'\n', ROOT/'docs'/'results.js': 'const AUDIT = '+json.dumps({**data, 'dashboard':dashboard(data), 'bootstrap':uncertainty}, indent=2)+';\n'}
    outputs[ROOT / 'results' / 'bootstrap.json'] = json.dumps(uncertainty, indent=2)+'\n'
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(data["models"][0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data["models"])
    outputs[ROOT / "docs" / "results.csv"] = buffer.getvalue()
    for path, content in outputs.items():
        if args.check:
            if not path.exists() or path.read_text()!=content:
                raise SystemExit(f'Stale generated file: {path}')
        else:
            path.write_text(content)
    for row in data['models']:
        print(f"{row['model_id']}: {row['trustworthiness']:.4f}")


if __name__ == '__main__':
    main()
