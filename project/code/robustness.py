"""K. Size-control robustness: control for non-embedding parameters.

The supplied protocol defines the size-controlled subset with the archive's
*reported total* parameters, which include the adaptive embedding tables.  This
script repeats the ranking and the fixed-budget selection with
`resources[k]["nonembedding"]` as the size variable, on both splits.

Post-hoc, descriptive analysis: the score is frozen, the final split is not
re-run, and no choice is made from these numbers.
"""
from __future__ import annotations

import math
import os
import sys

from _common import (BUDGETS, K_VALUES, bootstrap_drho, fmt, load_split, matched,
                     metrics, original_nsc, position_example, resource_estimate,
                     select_trials, summary, transition_counts, write_json,
                     write_table)
import cb_nsc


def main():
    """Non-embedding size control and fixed-budget selection; writes robustness.json."""
    out = {}
    for split in ('development', 'final'):
        d = load_split(split)
        keys, configs, quality = d['keys'], d['configs'], d['quality']
        ppl = d['ppl']
        scores = {
            'nsc': [original_nsc(configs[k]) for k in keys],
            'cb': [cb_nsc.score(configs[k]) for k in keys],
            'positional': [position_example(configs[k]) for k in keys],
            'flops': [resource_estimate(configs[k])['reference_flops_per_token'] for k in keys],
        }
        block = {}
        for size_name in ('total', 'nonembedding'):
            size = d[size_name]
            pairs = matched(keys, configs, size)
            rows = {m: metrics(s, quality, pairs) for m, s in scores.items()}
            block[size_name] = {
                'pairs': len(pairs),
                'ranking': rows,
                'transitions_cb_vs_nsc': transition_counts(scores['cb'], scores['nsc'], quality, pairs),
                'bootstrap_drho': bootstrap_drho(scores['cb'], scores['nsc'], quality),
            }
            table_rows = [[m, fmt(r['rho']), fmt(r['tau_all']), fmt(r['tau_ctrl']), r['pairs']]
                          for m, r in rows.items()]
            write_table(f'robustness_{size_name}_{split}',
                        ['method', 'rho', 'tau_all', 'tau_ctrl', 'pairs'], table_rows)

        # Fixed-budget selection with non-embedding parameter caps.
        sel = []
        for cap in BUDGETS:
            pool = [i for i, s in enumerate(d['nonembedding']) if s <= cap]
            for k in K_VALUES:
                if len(pool) < k:
                    continue
                oracle = min(ppl[i] for i in pool)
                results = {}
                for name, s in (('nsc', scores['nsc']), ('cb', scores['cb']),
                                ('flops', scores['flops']),
                                ('nonembedding_params', d['nonembedding'])):
                    best = select_trials(pool, s, k, ppl, seed=202627 + cap + k)
                    results[name] = {'best': summary(best), 'regret': summary([b - oracle for b in best]),
                                     'oracle_hits': sum(1 for b in best if b == oracle) / len(best)}
                best = select_trials(pool, None, k, ppl, seed=202627 + cap + k)
                results['random'] = {'best': summary(best),
                                     'regret': summary([b - oracle for b in best]),
                                     'oracle_hits': sum(1 for b in best if b == oracle) / len(best)}
                sel.append({'cap_nonembedding': cap, 'k': k, 'eligible': len(pool),
                            'oracle_ppl': oracle, 'methods': results})
        block['selection_nonembedding_caps'] = sel
        out[split] = block

        sel_rows = []
        for s in sel:
            for m, r in s['methods'].items():
                sel_rows.append([s['cap_nonembedding'] // 1_000_000, s['k'], s['eligible'], m,
                                 f"{r['best']['mean']:.3f}", f"{r['regret']['mean']:.3f}",
                                 f"{r['oracle_hits']:.3f}"])
        write_table(f'robustness_selection_{split}',
                    ['cap_M', 'k', 'eligible', 'method', 'best_ppl', 'regret', 'oracle_hit'],
                    sel_rows)

    path = write_json('robustness.json', out)
    for split in ('development', 'final'):
        b = out[split]
        print(f'== {split} ==')
        for size_name in ('total', 'nonembedding'):
            r = b[size_name]
            print(f"  size={size_name:13s} pairs={r['pairs']:3d}  "
                  f"NSC rho={fmt(r['ranking']['nsc']['rho'], 4)} tau_c={fmt(r['ranking']['nsc']['tau_ctrl'], 4)}  "
                  f"CB rho={fmt(r['ranking']['cb']['rho'], 4)} tau_c={fmt(r['ranking']['cb']['tau_ctrl'], 4)}  "
                  f"dRho={fmt(r['bootstrap_drho']['mean'], 5)} "
                  f"[{fmt(r['bootstrap_drho']['ci95'][0], 4)}, {fmt(r['bootstrap_drho']['ci95'][1], 4)}]")
        print('  selection under non-embedding caps (mean regret):')
        for s in b['selection_nonembedding_caps']:
            print(f"    {s['cap_nonembedding'] // 1_000_000}M k={s['k']} eligible={s['eligible']:2d}  "
                  f"NSC={fmt(s['methods']['nsc']['regret']['mean'], 3)}  "
                  f"CB={fmt(s['methods']['cb']['regret']['mean'], 3)}  "
                  f"random={fmt(s['methods']['random']['regret']['mean'], 3)}")
    print('\nwrote', path)


if __name__ == '__main__':
    main()
