"""P2: is CB-NSC anything more than a derived d-dependent down-weighting of the FFN term?

Post-hoc diagnostic, development split only.  Nothing here changes the frozen score
(`cb_nsc.py`) and the final split is not read.

The control is fixed in docs/p2_preregistration.md before this script was first run:

    S_lin = A(config) + sum_l lambda(d) * 2 * psi_MP(d, f_l, s),   lambda(d) = d s^2 / 2

A(config) is the non-FFN part of the frozen score.  S_lin is the first-order expansion of
S_CB in a = d s^4 f: psi_MP(d,d,s^2 sqrt(f)) = d^2 s^4 f + O(a^2) and
2 psi_MP(d,f,s) = 2 d f s^2 + O(s^4), so lambda(d) * 2 psi_MP reproduces the composite term
to leading order.  lambda is fixed by d and by the panel convention s = 0.02; no parameter
is fitted, and no alternative value of lambda is evaluated.

Decision rule (single criterion, pre-registered):

    indistinguishable  <=>  (95% CI of drho contains 0 AND 95% CI of dtau contains 0)
                            OR  |drho| < 0.005

Outputs results/controls.json.

Run: python project/code/controls.py
"""
from __future__ import annotations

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
sys.path.insert(0, HERE)
sys.path.insert(0, STARTER)

from evaluate import correlation, pair_summary, ranks  # noqa: E402
from nsc import psi_mp  # noqa: E402
import cb_nsc  # noqa: E402

SIGMA = cb_nsc.SIGMA
EQUIVALENCE_BOUND = 0.005
REPEATS = 2000
SEED = 20261121


# --------------------------------------------------------------------------- #
# Scores
# --------------------------------------------------------------------------- #
def lambda_d(d):
    """Derived FFN weight of the first-order expansion; no fitted constant."""
    return d * SIGMA ** 2 / 2.0


def s_lin(config):
    """First-order (small-a) expansion of the frozen CB-NSC score."""
    d, heads, inner = cb_nsc.layers(config)
    terms = []
    for h, f in zip(heads, inner):
        terms.append(3 * h * psi_mp(d, d // h, SIGMA))
        terms.append(psi_mp(d, d, SIGMA))
        terms.append(lambda_d(d) * 2.0 * psi_mp(d, f, SIGMA))
    return math.fsum(terms)


def s_cb(config):
    """Composed score for one configuration."""
    return cb_nsc.score(config)


def ffn_terms(config):
    """(linear, composite) FFN contributions, for the weight-ratio diagnostics."""
    d, _, inner = cb_nsc.layers(config)
    lin = math.fsum(lambda_d(d) * 2.0 * psi_mp(d, f, SIGMA) for f in inner)
    comp = math.fsum(cb_nsc.branch_capacity(d, f, SIGMA) for f in inner)
    return lin, comp


# --------------------------------------------------------------------------- #
# Evaluation helpers (same conventions as evaluate.py)
# --------------------------------------------------------------------------- #
def adjacency(keys, configs, resources):
    """adj[i][j] == 1 iff i and j form a size-controlled pair."""
    total = [resources[k]['total'] for k in keys]
    adj = [bytearray(len(keys)) for _ in keys]
    for i in range(len(keys)):
        for j in range(i):
            if (configs[keys[i]]['d_model'] == configs[keys[j]]['d_model']
                    and min(total[i], total[j]) / max(total[i], total[j]) >= 0.90):
                adj[i][j] = 1
                adj[j][i] = 1
    return adj


def pair_list(order, adj):
    """Size-controlled pairs among positions of `order` (a resample)."""
    pairs = []
    for a in range(len(order)):
        ia = order[a]
        row = adj[ia]
        for b in range(a):
            if row[order[b]]:
                pairs.append((a, b))
    return pairs


def metrics(scores, quality, pairs):
    """Rank correlation and size-controlled tau-b."""
    return {'rho': correlation(ranks(scores), ranks(quality)),
            'tau_ctrl': pair_summary(scores, quality, pairs)['tau_b']}


def bootstrap(order_all, adj, scores_a, scores_b, quality, repeats=REPEATS, seed=SEED):
    """Paired architecture bootstrap of the score differences."""
    n = len(order_all)
    rng = random.Random(seed)
    drho, dtau = [], []
    for _ in range(repeats):
        order = [rng.randrange(n) for _ in range(n)]
        q = [quality[i] for i in order]
        if len(set(q)) < 2:
            continue
        ra = ranks([scores_a[i] for i in order])
        rb = ranks([scores_b[i] for i in order])
        drho.append(correlation(ra, ranks(q)) - correlation(rb, ranks(q)))
        pairs = pair_list(order, adj)
        if pairs:
            sa = [scores_a[i] for i in order]
            sb = [scores_b[i] for i in order]
            dtau.append(pair_summary(sa, q, pairs)['tau_b'] - pair_summary(sb, q, pairs)['tau_b'])
    return drho, dtau


def interval(values):
    """2.5/97.5 percentiles of a bootstrap sample."""
    values = sorted(values)
    return [values[int(0.025 * len(values))], values[int(0.975 * len(values))]]


def main():
    """Run the S_lin control and write results/controls.json."""
    base = os.path.join(STARTER, 'data')
    configs = json.load(open(os.path.join(base, 'architectures.json')))
    resources = json.load(open(os.path.join(base, 'resources.json')))
    splits = json.load(open(os.path.join(base, 'splits.json')))
    labels = json.load(open(os.path.join(base, 'development_labels.json')))
    keys = splits['development']

    ppl = [labels[k]['valid_ppl'] for k in keys]
    quality = [-v for v in ppl]
    order_all = list(range(len(keys)))
    adj = adjacency(keys, configs, resources)
    pairs = pair_list(order_all, adj)

    s_nsc = [cb_nsc.ablation(configs[k]) for k in keys]
    cb_scores = [s_cb(configs[k]) for k in keys]
    lin_scores = [s_lin(configs[k]) for k in keys]

    point = {'nsc': metrics(s_nsc, quality, pairs),
             'cb': metrics(cb_scores, quality, pairs),
             'lin': metrics(lin_scores, quality, pairs)}
    drho_point = point['cb']['rho'] - point['lin']['rho']
    dtau_point = (point['cb']['tau_ctrl'] or 0.0) - (point['lin']['tau_ctrl'] or 0.0)

    # Weight diagnostics: how much of the score the two FFN terms differ by.
    ratios, totals = [], []
    for i, k in enumerate(keys):
        lin, comp = ffn_terms(configs[k])
        ratios.append(comp / lin if lin else 0.0)
        totals.append(abs(cb_scores[i] - lin_scores[i]) / cb_scores[i])
    weight = {'ffn_composite_over_linear_min': min(ratios),
              'ffn_composite_over_linear_median': statistics.median(ratios),
              'ffn_composite_over_linear_max': max(ratios),
              'total_score_rel_difference_median': statistics.median(totals),
              'lambda_d_range': [lambda_d(64), lambda_d(512)]}

    drho, dtau = bootstrap(order_all, adj, cb_scores, lin_scores, quality)
    ci_rho, ci_tau = interval(drho), interval(dtau)
    contains0_rho = ci_rho[0] <= 0.0 <= ci_rho[1]
    contains0_tau = ci_tau[0] <= 0.0 <= ci_tau[1]
    indistinguishable = (contains0_rho and contains0_tau) or abs(drho_point) < EQUIVALENCE_BOUND
    verdict = 'indistinguishable' if indistinguishable else 'distinguishable'

    out = {
        'status': 'post-hoc diagnostic, development split only',
        'criterion': '(CI95(drho) contains 0 AND CI95(dtau) contains 0) OR |drho| < 0.005',
        'equivalence_bound': EQUIVALENCE_BOUND,
        'repeats': REPEATS, 'seed': SEED,
        'architectures': len(keys), 'size_controlled_pairs': len(pairs),
        'scores': point,
        'drho_point': drho_point, 'dtau_point': dtau_point,
        'drho_mean': statistics.mean(drho), 'drho_ci95': ci_rho,
        'dtau_mean': statistics.mean(dtau), 'dtau_ci95': ci_tau,
        'contains_zero': {'drho': contains0_rho, 'dtau': contains0_tau},
        'verdict': verdict,
        'weight_diagnostics': weight,
        'final_split_read': False,
    }
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, 'controls.json'), 'w') as fh:
        json.dump(out, fh, indent=2, allow_nan=False)

    fmt = lambda v: 'n/a' if v is None else f'{v:+.6f}'
    print(f'development architectures {len(keys)}, size-controlled pairs {len(pairs)}')
    print(f"S_CB  rho {point['cb']['rho']:+.6f}  tau_ctrl {fmt(point['cb']['tau_ctrl'])}")
    print(f"S_lin rho {point['lin']['rho']:+.6f}  tau_ctrl {fmt(point['lin']['tau_ctrl'])}")
    print(f'Delta rho  {drho_point:+.6f}   bootstrap mean {statistics.mean(drho):+.6f}  '
          f'95% CI [{ci_rho[0]:+.6f}, {ci_rho[1]:+.6f}]')
    print(f'Delta tau  {dtau_point:+.6f}   bootstrap mean {statistics.mean(dtau):+.6f}  '
          f'95% CI [{ci_tau[0]:+.6f}, {ci_tau[1]:+.6f}]')
    print(f'FFN composite/linear: {weight["ffn_composite_over_linear_median"]:.3f} median '
          f'({weight["ffn_composite_over_linear_min"]:.3f}-{weight["ffn_composite_over_linear_max"]:.3f}); '
          f'total score difference median {weight["total_score_rel_difference_median"]:.2%}')
    print(f'verdict: {verdict}')


if __name__ == '__main__':
    main()
