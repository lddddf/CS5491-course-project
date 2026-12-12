"""G. Fixed-budget selection, in more detail.

For each cap and k the report gives mean regret.  This script adds the oracle
hit rate, the distribution of the best selected PPL, and the precision of the
selected set (fraction of picked designs that are in the true top-k of the
feasible pool).  Selection is over the archived *total* parameters, matching the
supplied evaluator.
"""
from __future__ import annotations

import random
import statistics

from _common import (BUDGETS, K_VALUES, load_split, original_nsc, resource_estimate,
                     select_trials, summary, write_json, write_table)
import cb_nsc


def precision_at_k(pool, ppl, chosen, k):
    """Fraction of the chosen set that is in the true top-k of the pool."""
    order = sorted(pool, key=lambda i: ppl[i])
    top = set(order[:k])
    return sum(1 for i in chosen if i in top) / len(chosen)


def main():
    """Oracle hit rate, regret quantiles and precision; writes selection_deep.json."""
    out = {}
    for split in ('development', 'final'):
        d = load_split(split)
        keys, configs, ppl = d['keys'], d['configs'], d['ppl']
        scores = {
            'nsc': [original_nsc(configs[k]) for k in keys],
            'cb': [cb_nsc.score(configs[k]) for k in keys],
            'params': d['total'],
            'flops': [resource_estimate(configs[k])['reference_flops_per_token'] for k in keys],
        }
        rows = []
        for cap in BUDGETS:
            pool = [i for i, s in enumerate(d['total']) if s <= cap]
            for k in K_VALUES:
                oracle = min(ppl[i] for i in pool)
                entry = {'cap': cap, 'k': k, 'eligible': len(pool), 'oracle_ppl': oracle, 'methods': {}}
                for name, s in scores.items():
                    rng = random.Random(202627 + cap + k)
                    best, hits, prec = [], 0, []
                    for _ in range(200):
                        order = list(pool)
                        rng.shuffle(order)
                        order.sort(key=lambda i: s[i], reverse=True)
                        chosen = order[:k]
                        b = min(ppl[i] for i in chosen)
                        best.append(b)
                        hits += (b == oracle)
                        prec.append(precision_at_k(pool, ppl, chosen, k))
                    entry['methods'][name] = {
                        'best': summary(best),
                        'regret': summary([b - oracle for b in best]),
                        'oracle_hit': hits / 200,
                        'precision_at_k': statistics.mean(prec),
                    }
                # random selection
                rng = random.Random(202627 + cap + k)
                best, hits, prec = [], 0, []
                for _ in range(200):
                    chosen = rng.sample(pool, k)
                    b = min(ppl[i] for i in chosen)
                    best.append(b)
                    hits += (b == oracle)
                    prec.append(precision_at_k(pool, ppl, chosen, k))
                entry['methods']['random'] = {
                    'best': summary(best),
                    'regret': summary([b - oracle for b in best]),
                    'oracle_hit': hits / 200,
                    'precision_at_k': statistics.mean(prec),
                }
                out.setdefault(split, []).append(entry)
                for m, r in entry['methods'].items():
                    rows.append([cap // 1_000_000, k, len(pool), m,
                                 f"{r['best']['mean']:.3f}", f"{r['best']['median']:.3f}",
                                 f"{r['regret']['mean']:.3f}", f"{r['regret']['p95']:.3f}",
                                 f"{r['oracle_hit']:.3f}", f"{r['precision_at_k']:.3f}"])
        write_table(f'selection_deep_{split}',
                    ['cap_M', 'k', 'eligible', 'method', 'best_mean', 'best_median',
                     'regret_mean', 'regret_p95', 'oracle_hit', 'precision_k'], rows)

    path = write_json('selection_deep.json', out)
    for split in ('development', 'final'):
        print(f'== {split} ==')
        for e in out[split]:
            print(f"  {e['cap'] // 1_000_000}M k={e['k']} eligible={e['eligible']:2d} oracle={e['oracle_ppl']:.2f}")
            for m in ('nsc', 'cb', 'params', 'random'):
                r = e['methods'][m]
                print(f"    {m:6s} best={r['best']['mean']:6.2f} regret={r['regret']['mean']:6.3f} "
                      f"hit={r['oracle_hit']:.2f} prec={r['precision_at_k']:.2f}")
    print('\nwrote', path)


if __name__ == '__main__':
    main()
