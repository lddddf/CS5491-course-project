"""Shared helpers for the post-hoc robustness analyses (standard library only).

These scripts read the frozen score and the archived labels; they never modify
`cb_nsc.py`, never re-run the evaluator for the final split, and write only new
files under results/.
"""
from __future__ import annotations

import json
import math
import os
import random
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
STARTER = os.path.abspath(os.path.join(PROJECT, '..', 'nsc-starter'))
RESULTS = os.path.join(PROJECT, 'results')
sys.path.insert(0, STARTER)
sys.path.insert(0, HERE)

from evaluate import BUDGETS, K_VALUES, REPEATS, correlation, pair_summary, ranks  # noqa: E402
from nsc import original_nsc, position_example, psi_mp, resource_estimate  # noqa: E402
import cb_nsc  # noqa: E402

SIGMA = cb_nsc.SIGMA
SPLITS = ('development', 'final')


def load_split(split):
    """Load configs, resources, keys, labels and size vectors for one split."""
    base = os.path.join(STARTER, 'data')
    configs = json.load(open(os.path.join(base, 'architectures.json')))
    resources = json.load(open(os.path.join(base, 'resources.json')))
    keys = json.load(open(os.path.join(base, 'splits.json')))[split]
    labels = json.load(open(os.path.join(base, split + '_labels.json')))
    field = 'valid_ppl' if split == 'development' else 'test_ppl'
    ppl = [labels[k][field] for k in keys]
    return {
        'split': split, 'keys': keys, 'configs': configs, 'resources': resources,
        'ppl': ppl, 'quality': [-v for v in ppl],
        'total': [resources[k]['total'] for k in keys],
        'nonembedding': [resources[k]['nonembedding'] for k in keys],
    }


def matched(keys, configs, size, ratio=0.9):
    """Within-width pairs whose size ratio is at least the given ratio."""
    return [(i, j) for i in range(len(keys)) for j in range(i)
            if configs[keys[i]]['d_model'] == configs[keys[j]]['d_model']
            and min(size[i], size[j]) / max(size[i], size[j]) >= ratio]


def metrics(scores, quality, pairs):
    """Spearman rho, all-pairs tau-b and size-controlled tau-b for one score."""
    all_pairs = [(i, j) for i in range(len(scores)) for j in range(i)]
    return {'rho': correlation(ranks(scores), ranks(quality)),
            'tau_all': pair_summary(scores, quality, all_pairs)['tau_b'],
            'tau_ctrl': pair_summary(scores, quality, pairs)['tau_b'],
            'pairs': len(pairs)}


def transition_counts(scores_a, scores_b, quality, pairs):
    """Count pair-level agreements of two scores with the quality order."""
    out = {'both': 0, 'a_only': 0, 'b_only': 0, 'neither': 0}
    for i, j in pairs:
        da = (scores_a[i] > scores_a[j]) - (scores_a[i] < scores_a[j])
        db = (scores_b[i] > scores_b[j]) - (scores_b[i] < scores_b[j])
        dq = (quality[i] > quality[j]) - (quality[i] < quality[j])
        if not da or not db or not dq:
            continue
        if da == dq and db == dq:
            out['both'] += 1
        elif da == dq:
            out['a_only'] += 1
        elif db == dq:
            out['b_only'] += 1
        else:
            out['neither'] += 1
    return out


def bootstrap_drho(a, b, quality, repeats=2000, seed=20261204):
    """Architecture-level bootstrap of rho(a) - rho(b); mean and 95% interval."""
    rng = random.Random(seed)
    n = len(quality)
    diffs = []
    for _ in range(repeats):
        idx = [rng.randrange(n) for _ in range(n)]
        q = [quality[i] for i in idx]
        if len(set(q)) < 2:
            continue
        diffs.append(correlation(ranks([a[i] for i in idx]), ranks(q))
                     - correlation(ranks([b[i] for i in idx]), ranks(q)))
    diffs.sort()
    return {'mean': statistics.mean(diffs),
            'ci95': [diffs[int(0.025 * len(diffs))], diffs[int(0.975 * len(diffs))]],
            'repeats': repeats, 'seed': seed}


def select_trials(pool, scores, k, ppl, trials=REPEATS, seed=202627):
    """Return raw best-PPL values over random tie-breaking (or random picks)."""
    rng = random.Random(seed)
    best = []
    for _ in range(trials):
        if scores is None:
            chosen = rng.sample(pool, k)
        else:
            order = list(pool)
            rng.shuffle(order)
            order.sort(key=lambda i: scores[i], reverse=True)
            chosen = order[:k]
        best.append(min(ppl[i] for i in chosen))
    return best


def summary(values):
    """Mean, median, 5/95 percentiles, min/max and population sd."""
    values = sorted(values)
    return {'mean': statistics.mean(values),
            'median': statistics.median(values),
            'p05': values[int(0.05 * len(values))],
            'p95': values[int(0.95 * len(values))],
            'min': values[0], 'max': values[-1],
            'sd': statistics.pstdev(values)}


def write_json(name, obj):
    """Serialise an object to results/<name> and return the path."""
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, name)
    with open(path, 'w') as fh:
        json.dump(obj, fh, indent=2, allow_nan=False)
    return path


def write_table(name, header, rows):
    """Write a CSV and a Markdown copy of a table under results/tables."""
    tables = os.path.join(RESULTS, 'tables')
    os.makedirs(tables, exist_ok=True)
    with open(os.path.join(tables, name + '.csv'), 'w', newline='') as fh:
        import csv
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) for i, h in enumerate(header)]
    lines = ['| ' + ' | '.join(str(h).ljust(widths[i]) for i, h in enumerate(header)) + ' |',
             '|' + '|'.join('-' * (w + 2) for w in widths) + '|']
    for row in rows:
        lines.append('| ' + ' | '.join(str(c).ljust(widths[i]) for i, c in enumerate(row)) + ' |')
    with open(os.path.join(tables, name + '.md'), 'w') as fh:
        fh.write('\n'.join(lines) + '\n')


def fmt(value, digits=6):
    """Format a float for the generated tables."""
    return 'n/a' if value is None else f'{value:.{digits}f}'
