"""H. Inference for the ranking difference.

Two bootstrap schemes (iid over architectures, and stratified within width
groups) plus an exact sign test on the discordant size-controlled pairs.  The
pair counts overlap, so the sign test is reported as exact but descriptive; the
bootstrap is the inference used in the report.
"""
from __future__ import annotations

import math
import random
import statistics

from _common import (correlation, fmt, load_split, matched, original_nsc, pair_summary,
                     ranks, write_json, write_table)
import cb_nsc


def stratified_drho(a, b, quality, configs, keys, repeats=2000, seed=20261204):
    """Bootstrap rho(a) - rho(b) resampling within d_model groups."""
    groups = {}
    for i, k in enumerate(keys):
        groups.setdefault(configs[k]['d_model'], []).append(i)
    rng = random.Random(seed)
    diffs = []
    for _ in range(repeats):
        idx = []
        for members in groups.values():
            idx.extend(rng.choice(members) for _ in members)
        q = [quality[i] for i in idx]
        if len(set(q)) < 2:
            continue
        diffs.append(correlation(ranks([a[i] for i in idx]), ranks(q))
                     - correlation(ranks([b[i] for i in idx]), ranks(q)))
    diffs.sort()
    return {'mean': statistics.mean(diffs),
            'ci95': [diffs[int(0.025 * len(diffs))], diffs[int(0.975 * len(diffs))]],
            'repeats': repeats, 'seed': seed}


def iid_drho(a, b, quality, repeats=2000, seed=20261204):
    """Bootstrap rho(a) - rho(b) resampling architectures independently."""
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


def sign_test(b, c):
    """Exact two-sided binomial test on b successes vs c failures."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def main():
    """Write iid/stratified intervals and the sign test to results/inference.json."""
    out = {}
    for split in ('development', 'final'):
        d = load_split(split)
        keys, configs, quality = d['keys'], d['configs'], d['quality']
        nsc = [original_nsc(configs[k]) for k in keys]
        cb = [cb_nsc.score(configs[k]) for k in keys]
        pairs = matched(keys, configs, d['total'])
        transitions = {'both': 0, 'cb_only': 0, 'nsc_only': 0, 'neither': 0}
        for i, j in pairs:
            dn = (nsc[i] > nsc[j]) - (nsc[i] < nsc[j])
            dc = (cb[i] > cb[j]) - (cb[i] < cb[j])
            dq = (quality[i] > quality[j]) - (quality[i] < quality[j])
            if not dn or not dc or not dq:
                continue
            if dn == dq and dc == dq:
                transitions['both'] += 1
            elif dc == dq:
                transitions['cb_only'] += 1
            elif dn == dq:
                transitions['nsc_only'] += 1
            else:
                transitions['neither'] += 1
        out[split] = {
            'iid_bootstrap_drho': iid_drho(cb, nsc, quality),
            'stratified_bootstrap_drho': stratified_drho(cb, nsc, quality, configs, keys),
            'discordant_pairs': transitions,
            'exact_sign_test_p': sign_test(transitions['cb_only'], transitions['nsc_only']),
            'rho_cb': correlation(ranks(cb), ranks(quality)),
            'rho_nsc': correlation(ranks(nsc), ranks(quality)),
        }
        write_table(f'inference_{split}',
                    ['scheme', 'mean_drho', 'ci_low', 'ci_high'],
                    [['iid', fmt(out[split]['iid_bootstrap_drho']['mean']),
                      fmt(out[split]['iid_bootstrap_drho']['ci95'][0]),
                      fmt(out[split]['iid_bootstrap_drho']['ci95'][1])],
                     ['stratified', fmt(out[split]['stratified_bootstrap_drho']['mean']),
                      fmt(out[split]['stratified_bootstrap_drho']['ci95'][0]),
                      fmt(out[split]['stratified_bootstrap_drho']['ci95'][1])]])

    path = write_json('inference.json', out)
    for split in ('development', 'final'):
        r = out[split]
        print(f'== {split} ==')
        print(f"  iid        dRho={fmt(r['iid_bootstrap_drho']['mean'], 5)} "
              f"[{fmt(r['iid_bootstrap_drho']['ci95'][0], 4)}, {fmt(r['iid_bootstrap_drho']['ci95'][1], 4)}]")
        print(f"  stratified dRho={fmt(r['stratified_bootstrap_drho']['mean'], 5)} "
              f"[{fmt(r['stratified_bootstrap_drho']['ci95'][0], 4)}, {fmt(r['stratified_bootstrap_drho']['ci95'][1], 4)}]")
        print(f"  discordant pairs: {r['discordant_pairs']}  exact sign-test p={r['exact_sign_test_p']:.4f}")
    print('\nwrote', path)


if __name__ == '__main__':
    main()
