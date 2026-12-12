"""Analysis tables for the CB-NSC project.

Reads the evaluator output written by run_split.py and produces every number
quoted in the report, as results/analysis.json plus Markdown/CSV tables in
results/tables/.

Development analysis is always produced; final analysis is added when
results/final_results.json exists.

Run: python project/code/analyze.py
"""
from __future__ import annotations

import csv
import json
import math
import os
import random
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, '..'))
STARTER = os.path.abspath(os.path.join(PROJECT, '..', 'nsc-starter'))
RESULTS = os.path.join(PROJECT, 'results')
TABLES = os.path.join(RESULTS, 'tables')
sys.path.insert(0, STARTER)
sys.path.insert(0, HERE)

from evaluate import correlation, pair_summary, ranks  # noqa: E402
from nsc import original_nsc, psi_mp  # noqa: E402
import cb_nsc  # noqa: E402

SIGMA = 0.02


def load_json(path):
    """Load a JSON file from results/."""
    with open(path) as fh:
        return json.load(fh)


def write_table(name, header, rows):
    """Write a table under results/tables as CSV and Markdown."""
    os.makedirs(TABLES, exist_ok=True)
    with open(os.path.join(TABLES, name + '.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    widths = [len(str(h)) for h in header]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))
    lines = ['| ' + ' | '.join(str(h).ljust(widths[i]) for i, h in enumerate(header)) + ' |',
             '|' + '|'.join('-' * (w + 2) for w in widths) + '|']
    for row in rows:
        lines.append('| ' + ' | '.join(str(c).ljust(widths[i]) for i, c in enumerate(row)) + ' |')
    with open(os.path.join(TABLES, name + '.md'), 'w') as fh:
        fh.write('\n'.join(lines) + '\n')


def fmt(value, digits=6):
    """Format a float for a table."""
    return 'n/a' if value is None else f'{value:.{digits}f}'


def matched_pairs(keys, configs, resources):
    """Within-width pairs whose total size ratio is at least 0.90."""
    total = [resources[k]['total'] for k in keys]
    return [(i, j) for i in range(len(keys)) for j in range(i)
            if configs[keys[i]]['d_model'] == configs[keys[j]]['d_model']
            and min(total[i], total[j]) / max(total[i], total[j]) >= 0.90]


def bootstrap_delta(keys, configs, resources, scores_a, scores_b, quality, repeats=2000, seed=20261117):
    """Architecture-level bootstrap of a rank-statistic difference."""
    n = len(keys)
    rng = random.Random(seed)
    deltas = []
    for _ in range(repeats):
        sample = [rng.randrange(n) for _ in range(n)]
        q = [quality[i] for i in sample]
        if len(set(q)) < 2:
            continue
        ra = correlation(ranks([scores_a[i] for i in sample]), ranks(q))
        rb = correlation(ranks([scores_b[i] for i in sample]), ranks(q))
        deltas.append(rb - ra)
    deltas.sort()
    return {'mean': statistics.mean(deltas),
            'ci95': [deltas[int(0.025 * len(deltas))], deltas[int(0.975 * len(deltas))]],
            'repeats': repeats}


def residual_ranks(values, covariate):
    """Rank residual after a linear fit on log parameters."""
    rv, rx = ranks(values), ranks(covariate)
    mx, my = statistics.mean(rx), statistics.mean(rv)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, rv))
    den = sum((a - mx) ** 2 for a in rx)
    slope = num / den if den else 0.0
    return [b - (my + slope * (a - mx)) for a, b in zip(rx, rv)]


def analyse_split(split, configs, resources, splits, labels):
    """Compute the ranking, selection and ablation block for one split."""
    keys = splits[split]
    label = 'valid_ppl' if split == 'development' else 'test_ppl'
    ppl = [labels[k][label] for k in keys]
    quality = [-v for v in ppl]
    n = len(keys)
    results = load_json(os.path.join(RESULTS, f'{split}_results.json'))

    methods = ['original_nsc', 'position_example', 'student', 'ablation',
               'reported_parameters', 'reference_flops']
    table = []
    for m in methods:
        r = results['ranking'][m]
        table.append([m, fmt(r['spearman_rho']), fmt(r['all_pairs']['tau_b']),
                      fmt(r['size_controlled_pairs']['tau_b']),
                      r['size_controlled_pairs']['pairs']])
    write_table(f'{split}_ranking', ['method', 'spearman_rho', 'kendall_tau_b',
                                     'size_controlled_tau_b', 'pairs'], table)

    sel_rows = []
    for s in results['selection']:
        for m, v in s['methods'].items():
            sel_rows.append([s['parameter_cap'] // 1_000_000, s['k'], s['eligible'],
                             m, f"{v['mean_best_ppl']:.3f}", f"{v['mean_regret']:.3f}",
                             f"{s['oracle_ppl']:.3f}"])
    write_table(f'{split}_selection',
                ['cap_M', 'k', 'eligible', 'method', 'best_ppl', 'regret', 'oracle_ppl'],
                sel_rows)

    # Per-width rank correlation.
    width_rows = []
    for d in sorted({configs[k]['d_model'] for k in keys}):
        idx = [i for i in range(n) if configs[keys[i]]['d_model'] == d]
        q = [quality[i] for i in idx]
        width_rows.append([d, len(idx),
                           fmt(correlation(ranks([original_nsc(configs[keys[i]]) for i in idx]), ranks(q))),
                           fmt(correlation(ranks([cb_nsc.score(configs[keys[i]]) for i in idx]), ranks(q)))])
    write_table(f'{split}_per_width', ['d_model', 'n', 'rho_nsc', 'rho_cb_nsc'], width_rows)

    # Pair transitions between NSC and CB-NSC on size-controlled pairs.
    pairs = matched_pairs(keys, configs, resources)
    s_nsc = [original_nsc(configs[k]) for k in keys]
    s_cb = [cb_nsc.score(configs[k]) for k in keys]
    transitions = {'nsc_only': 0, 'cb_only': 0, 'both': 0, 'neither': 0}
    for i, j in pairs:
        dn = (s_nsc[i] > s_nsc[j]) - (s_nsc[i] < s_nsc[j])
        dc = (s_cb[i] > s_cb[j]) - (s_cb[i] < s_cb[j])
        dq = (quality[i] > quality[j]) - (quality[i] < quality[j])
        if dq == 0 or dn == 0 or dc == 0:
            continue
        if dn == dq and dc == dq:
            transitions['both'] += 1
        elif dn != dq and dc == dq:
            transitions['cb_only'] += 1
        elif dn == dq and dc != dq:
            transitions['nsc_only'] += 1
        else:
            transitions['neither'] += 1
    write_table(f'{split}_pair_transitions',
                ['category', 'count'],
                [['both methods order the pair correctly', transitions['both']],
                 ['only CB-NSC correct', transitions['cb_only']],
                 ['only NSC correct', transitions['nsc_only']],
                 ['neither correct', transitions['neither']],
                 ['pairs considered', len(pairs)]])

    # Bootstrap and partial correlations.
    total = [resources[k]['total'] for k in keys]
    logp = [math.log(t) for t in total]
    rq = residual_ranks(quality, logp)
    boot = bootstrap_delta(keys, configs, resources, s_nsc, s_cb, quality)
    partial = {'nsc': correlation(residual_ranks(s_nsc, logp), rq),
               'cb': correlation(residual_ranks(s_cb, logp), rq)}
    disp = sorted(abs(a - b) for a, b in zip(ranks(s_nsc), ranks(s_cb)))

    # FFN component diagnostics.
    ffn_add, ffn_comp, shares = [], [], []
    for k in keys:
        d = configs[k]['d_model']
        inner = configs[k]['d_inner'] if isinstance(configs[k]['d_inner'], list) else \
            [configs[k]['d_inner']] * configs[k]['n_layer']
        ffn_add.append(math.fsum(2 * psi_mp(d, f) for f in inner))
        ffn_comp.append(math.fsum(cb_nsc.branch_capacity(d, f) for f in inner))
        shares.append(ffn_comp[-1] / ffn_add[-1])
    ffn_stats = {
        'share_min': min(shares), 'share_median': statistics.median(shares), 'share_max': max(shares),
        'rho_additive_ffn_vs_quality': correlation(ranks(ffn_add), ranks(quality)),
        'rho_composed_ffn_vs_quality': correlation(ranks(ffn_comp), ranks(quality)),
        'rho_additive_ffn_vs_params': correlation(ranks(ffn_add), ranks(total)),
        'rho_nsc_vs_cb': correlation(ranks(s_nsc), ranks(s_cb)),
    }
    ffn_stats['fraction_of_nsc_in_ffn_median'] = statistics.median(
        [ffn_add[i] / s_nsc[i] for i in range(n)])

    exercise = {
        'architectures': n,
        'architectures_with_ffn_branch': sum(1 for k in keys if configs[k]['n_layer'] > 0),
        'share_range': [min(shares), max(shares)],
        'score_change_fraction': [1 - max(s_cb[i] / s_nsc[i] for i in range(n)),
                                  1 - min(s_cb[i] / s_nsc[i] for i in range(n))],
        'pairs_considered': len(pairs),
        'pairs_flipped': sum(1 for i, j in pairs
                             if ((s_nsc[i] > s_nsc[j]) - (s_nsc[i] < s_nsc[j])) !=
                                ((s_cb[i] > s_cb[j]) - (s_cb[i] < s_cb[j]))),
    }

    return {
        'split': split, 'label': label, 'architectures': n,
        'ranking': table,
        'selection': sel_rows,
        'pair_transitions': transitions,
        'bootstrap_delta_rho': boot,
        'partial_rho_given_log_params': partial,
        'rank_displacement': {'median': disp[len(disp) // 2],
                              'p90': disp[int(0.9 * len(disp))], 'max': disp[-1],
                              'gt10': sum(1 for v in disp if v > 10)},
        'ffn_component': ffn_stats,
        'mechanism_exercise': exercise,
    }


def main():
    """Write results/analysis.json and the report tables."""
    configs = load_json(os.path.join(STARTER, 'data', 'architectures.json'))
    resources = load_json(os.path.join(STARTER, 'data', 'resources.json'))
    splits = load_json(os.path.join(STARTER, 'data', 'splits.json'))
    os.makedirs(TABLES, exist_ok=True)
    out = {}
    dev_labels = load_json(os.path.join(STARTER, 'data', 'development_labels.json'))
    out['development'] = analyse_split('development', configs, resources, splits, dev_labels)
    final_path = os.path.join(RESULTS, 'final_results.json')
    if os.path.exists(final_path):
        final_labels = load_json(os.path.join(STARTER, 'data', 'final_labels.json'))
        out['final'] = analyse_split('final', configs, resources, splits, final_labels)

    if os.path.exists(os.path.join(RESULTS, 'mechanism_checks.json')):
        out['mechanism_checks'] = load_json(os.path.join(RESULTS, 'mechanism_checks.json'))

    with open(os.path.join(RESULTS, 'analysis.json'), 'w') as fh:
        json.dump(out, fh, indent=2, allow_nan=False)

    for split in ('development', 'final'):
        if split not in out:
            continue
        a = out[split]
        print(f'== {split} ==')
        for name, rho, tau, ctrl, pairs in a['ranking']:
            print(f'  {name:20s} rho={rho} tau={tau} controlled={ctrl}')
        print('  pair transitions:', a['pair_transitions'])
        print('  delta rho 95% CI:', ['%.6f' % v for v in a['bootstrap_delta_rho']['ci95']])
        print('  partial rho given log params:', {k: '%.6f' % v for k, v in a['partial_rho_given_log_params'].items()})
        print('  rank displacement:', a['rank_displacement'])
        print('  mechanism exercise:', a['mechanism_exercise'])
        print('  ffn component:', {k: (round(v, 6) if isinstance(v, float) else v)
                                   for k, v in a['ffn_component'].items()})
    print('\nwrote', os.path.join(RESULTS, 'analysis.json'), 'and tables in', TABLES)


if __name__ == '__main__':
    main()
