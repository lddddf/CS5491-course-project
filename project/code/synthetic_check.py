"""E. Synthetic validation of the branch-capacity unit.

The course allows synthetic or linear experiments to validate a reference model
(they cannot establish Transformer performance).  This experiment asks a
ranking question on a grid of (d, f, s): which closed form orders the *exact*
composed-branch capacity better, psi_b(d, f, s) or the additive 2 psi(d, f, s)?

A trained comparison of serial vs parallel wirings is deliberately not run: with
stacked weights the two wirings are the same linearised map (the counterfactual
in mechanism_checks shows a maximum difference of 3.5e-18), so training would
compare identical function classes and could not separate the two scorings.
The grid below is the part that can be validated without such a confound.
"""
from __future__ import annotations

import math
import random
import statistics

from _common import correlation, fmt, psi_mp, ranks, write_json, write_table
from mechanism_checks import _logdet_spd, _matmul_fast, _randn, _transpose


def exact_capacity(d, f, sigma, trials, seed):
    """Monte Carlo mean and standard error of ln det(I + BB^T)."""
    rng = random.Random(seed)
    values = []
    for _ in range(trials):
        w1 = _randn(f, d, sigma, rng)
        w2 = _randn(d, f, sigma, rng)
        b = _matmul_fast(w2, w1)
        gram = _matmul_fast(b, _transpose(b))
        for i in range(d):
            gram[i][i] += 1.0
        values.append(_logdet_spd(gram))
    return statistics.mean(values), statistics.pstdev(values) / math.sqrt(trials)


def main():
    """Rank the exact capacity against both closed forms on a (d, f, s) grid."""
    grid = []
    for d in (8, 16):
        for ratio in (1, 2, 4, 8):
            for s in (0.02, 0.05, 0.10):
                f = d * ratio
                mc, se = exact_capacity(d, f, s, trials=200, seed=20261204 + d * 100 + ratio * 10 + int(s * 100))
                grid.append({'d': d, 'f': f, 's': s, 'exact': mc, 'se': se,
                             'composed': psi_mp(d, d, s * s * math.sqrt(f)),
                             'additive': 2 * psi_mp(d, f, s)})

    exact = [r['exact'] for r in grid]
    comp = [r['composed'] for r in grid]
    add = [r['additive'] for r in grid]
    overall = {'rho_exact_vs_composed': correlation(ranks(exact), ranks(comp)),
               'rho_exact_vs_additive': correlation(ranks(exact), ranks(add)),
               'n_cells': len(grid)}
    per_s = []
    for s in (0.02, 0.05, 0.10):
        rows = [r for r in grid if r['s'] == s]
        per_s.append({'s': s, 'n': len(rows),
                      'rho_composed': correlation(ranks([r['exact'] for r in rows]),
                                                  ranks([r['composed'] for r in rows])),
                      'rho_additive': correlation(ranks([r['exact'] for r in rows]),
                                                  ranks([r['additive'] for r in rows]))})
    # within-width ordering over f at fixed d and s
    per_width = []
    for d in (8, 16):
        for s in (0.02, 0.05, 0.10):
            rows = [r for r in grid if r['d'] == d and r['s'] == s]
            per_width.append({'d': d, 's': s, 'n': len(rows),
                              'rho_composed': correlation(ranks([r['exact'] for r in rows]),
                                                          ranks([r['composed'] for r in rows])),
                              'rho_additive': correlation(ranks([r['exact'] for r in rows]),
                                                          ranks([r['additive'] for r in rows]))})

    out = {'grid': grid, 'overall': overall, 'per_s': per_s, 'per_width': per_width,
           'note': 'exact = Monte Carlo mean of ln det(I + BB^T), 200 draws per cell'}
    path = write_json('synthetic.json', out)

    rows = [[r['d'], r['f'], f"{r['s']:.2f}", f"{r['exact']:.4f}", f"{r['se']:.4f}",
             f"{r['composed']:.4f}", f"{r['additive']:.4f}",
             f"{r['composed'] / r['exact']:.3f}", f"{r['additive'] / r['exact']:.3f}"] for r in grid]
    write_table('synthetic_grid', ['d', 'f', 's', 'exact', 'se', 'composed', 'additive',
                                   'composed/exact', 'additive/exact'], rows)

    print(f"grid cells: {len(grid)}")
    print(f"exact vs composed: rho={fmt(overall['rho_exact_vs_composed'], 4)}")
    print(f"exact vs additive: rho={fmt(overall['rho_exact_vs_additive'], 4)}")
    for r in per_s:
        print(f"  s={r['s']:.2f}: composed={fmt(r['rho_composed'], 4)} additive={fmt(r['rho_additive'], 4)}")
    print('wrote', path)


if __name__ == '__main__':
    main()
