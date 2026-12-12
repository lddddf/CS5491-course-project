"""F. Sensitivity of the frozen ranking to the conventions it inherits.

The score fixes s = 0.02 and 512 quadrature steps from the panel convention, and
folds the activation into a unit gain.  This script varies each of these (one at
a time) and reports how much the ranking moves.  This is a sensitivity check,
not a search: s = 0.02 remains the reported score.

Post-hoc, descriptive.
"""
from __future__ import annotations

import math

from _common import (SIGMA, correlation, fmt, load_split, psi_mp, ranks,
                     write_json, write_table)
import cb_nsc


def score_at(config, s, steps=512, gain=1.0):
    """Composed score at init scale s, quadrature steps and activation gain."""
    d, heads, inner = cb_nsc.layers(config)
    att = math.fsum(3 * h * psi_mp(d, d // h, s, steps=steps) + psi_mp(d, d, s, steps=steps)
                    for h in heads)
    ffn = math.fsum(psi_mp(d, d, gain * s * s * math.sqrt(f), steps=steps) for f in inner)
    return att + ffn


def nsc_at(config, s, steps=512):
    """Original additive score at init scale s."""
    d, heads, inner = cb_nsc.layers(config)
    att = math.fsum(3 * h * psi_mp(d, d // h, s, steps=steps) + psi_mp(d, d, s, steps=steps)
                    for h in heads)
    ffn = math.fsum(2 * psi_mp(d, f, s, steps=steps) for f in inner)
    return att + ffn


def main():
    """Sweep s, quadrature steps and gain; write results/sensitivity.json."""
    out = {}
    for split in ('development', 'final'):
        d = load_split(split)
        keys, configs, quality = d['keys'], d['configs'], d['quality']

        base_cb = [score_at(configs[k], SIGMA) for k in keys]
        base_nsc = [nsc_at(configs[k], SIGMA) for k in keys]

        # 1. initialisation scale s
        s_rows = []
        for s in (0.01, 0.02, 0.05):
            cb = [score_at(configs[k], s) for k in keys]
            nsc = [nsc_at(configs[k], s) for k in keys]
            s_rows.append({'s': s,
                           'rho_cb': correlation(ranks(cb), ranks(quality)),
                           'rho_nsc': correlation(ranks(nsc), ranks(quality)),
                           'rank_corr_cb_vs_base': correlation(ranks(cb), ranks(base_cb)),
                           'rank_corr_nsc_vs_base': correlation(ranks(nsc), ranks(base_nsc))})

        # 2. quadrature steps
        step_rows = []
        for steps in (512, 1024):
            cb = [score_at(configs[k], SIGMA, steps=steps) for k in keys]
            rel = max(abs(cb[i] - base_cb[i]) / base_cb[i] for i in range(len(keys)))
            step_rows.append({'steps': steps,
                              'max_rel_diff_vs_512': rel,
                              'rank_corr_vs_512': correlation(ranks(cb), ranks(base_cb))})

        # 3. activation gain (absorbed into the branch scale)
        gain_rows = []
        for gain in (0.5, 1.0, 2.0):
            cb = [score_at(configs[k], SIGMA, gain=gain) for k in keys]
            gain_rows.append({'gain': gain,
                              'rho_cb': correlation(ranks(cb), ranks(quality)),
                              'rank_corr_vs_gain1': correlation(ranks(cb), ranks(base_cb)),
                              'mean_rel_change': sum(
                                  abs(cb[i] - base_cb[i]) / base_cb[i] for i in range(len(keys))) / len(keys)})

        out[split] = {'s_grid': s_rows, 'steps': step_rows, 'activation_gain': gain_rows}
        rows = [[str(r['s']), fmt(r['rho_cb'], 4), fmt(r['rho_nsc'], 4),
                 fmt(r['rank_corr_cb_vs_base'], 5)] for r in s_rows]
        write_table(f'sensitivity_s_{split}', ['s', 'rho_cb', 'rho_nsc', 'rank_corr_vs_s002'], rows)

    path = write_json('sensitivity.json', out)
    for split in ('development', 'final'):
        print(f'== {split} ==')
        for r in out[split]['s_grid']:
            print(f"  s={r['s']:.2f}: rho(CB)={fmt(r['rho_cb'], 4)} rho(NSC)={fmt(r['rho_nsc'], 4)} "
                  f"rank corr vs s=0.02: CB={fmt(r['rank_corr_cb_vs_base'], 5)}")
        for r in out[split]['steps']:
            print(f"  steps={r['steps']:4d}: max rel diff={r['max_rel_diff_vs_512']:.1e} "
                  f"rank corr={fmt(r['rank_corr_vs_512'], 6)}")
        for r in out[split]['activation_gain']:
            print(f"  gain={r['gain']:.1f}: rho={fmt(r['rho_cb'], 4)} "
                  f"rank corr vs g=1: {fmt(r['rank_corr_vs_gain1'], 6)} mean rel change={r['mean_rel_change']:.2%}")
    print('\nwrote', path)


if __name__ == '__main__':
    main()
