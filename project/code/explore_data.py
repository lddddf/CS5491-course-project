"""Exploratory statistics for the NSC panel (development split only).

Reads the supplied starter data, prints structural summaries and simple
univariate rank correlations of candidate features with quality (-PPL).

Run:  python project/code/explore_data.py
"""
import json
import math
import os
import statistics
import sys
from collections import Counter

STARTER = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'nsc-starter')
sys.path.insert(0, os.path.abspath(STARTER))

from nsc import original_nsc, layer_capacities, position_example, resource_estimate  # noqa: E402


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        for k in order[i:j]:
            out[k] = (i + 1 + j) / 2
        i = j
    return out


def pearson(x, y):
    mx, my = statistics.mean(x), statistics.mean(y)
    dx = [v - mx for v in x]
    dy = [v - my for v in y]
    den = math.sqrt(sum(v * v for v in dx) * sum(v * v for v in dy))
    return sum(a * b for a, b in zip(dx, dy)) / den if den else float('nan')


def spearman(a, b):
    return pearson(ranks(a), ranks(b))


def main():
    base = os.path.join(STARTER, 'data')
    configs = json.load(open(os.path.join(base, 'architectures.json')))
    resources = json.load(open(os.path.join(base, 'resources.json')))
    splits = json.load(open(os.path.join(base, 'splits.json')))
    labels = json.load(open(os.path.join(base, 'development_labels.json')))

    keys = splits['development']
    print(f'development architectures: {len(keys)}')
    print('label fields:', list(labels[keys[0]]))
    ppl = [labels[k]['valid_ppl'] for k in keys]
    quality = [-v for v in ppl]
    print('PPL min/median/max: %.2f / %.2f / %.2f' % (min(ppl), statistics.median(ppl), max(ppl)))

    print('\n-- structural summary (development) --')
    print('d_model:', Counter(configs[k]['d_model'] for k in keys))
    print('n_layer:', sorted(Counter(configs[k]['n_layer'] for k in keys).items()))
    print('mem_len:', Counter(configs[k]['mem_len'] for k in keys))
    print('pre_lnorm:', Counter(configs[k]['pre_lnorm'] for k in keys))
    print('adaptive:', Counter(configs[k]['adaptive'] for k in keys))
    print('div_val:', Counter(configs[k]['div_val'] for k in keys))
    het_ffn = sum(1 for k in keys if len(set(configs[k]['d_inner'])) > 1)
    het_head = sum(1 for k in keys if len(set(configs[k]['n_head'])) > 1)
    print(f'heterogeneous FFN allocation: {het_ffn}/{len(keys)}')
    print(f'heterogeneous head allocation: {het_head}/{len(keys)}')
    print('FFN width range across all layers:',
          min(min(configs[k]['d_inner']) for k in keys), max(max(configs[k]['d_inner']) for k in keys))

    print('\n-- univariate Spearman rho vs -PPL (development) --')
    feats = {}
    feats['original_nsc'] = [original_nsc(configs[k]) for k in keys]
    feats['position_example'] = [position_example(configs[k]) for k in keys]
    feats['reported_parameters'] = [resources[k]['total'] for k in keys]
    feats['nonembedding_params'] = [resources[k]['nonembedding'] for k in keys]
    feats['reference_flops'] = [resource_estimate(configs[k])['reference_flops_per_token'] for k in keys]
    feats['d_model'] = [configs[k]['d_model'] for k in keys]
    feats['n_layer'] = [configs[k]['n_layer'] for k in keys]
    feats['log_d_model'] = [math.log(configs[k]['d_model']) for k in keys]
    feats['mean_ffn_ratio'] = [sum(configs[k]['d_inner']) / len(configs[k]['d_inner']) / configs[k]['d_model']
                               for k in keys]
    for name, values in feats.items():
        print(f'{name:22s} rho={spearman(values, quality):+.4f}')

    # Does depth help or hurt at fixed width?
    print('\n-- PPL by d_model --')
    for d in sorted(set(configs[k]['d_model'] for k in keys)):
        sub = [(k, labels[k]['valid_ppl']) for k in keys if configs[k]['d_model'] == d]
        p = [v for _, v in sub]
        print(f'd={d:4d} n={len(sub):3d} PPL min/med/max = {min(p):8.2f} {statistics.median(p):8.2f} {max(p):8.2f}')

    # Depth/width trade-off: within a width group, is more depth better?
    print('\n-- within-width Spearman rho of n_layer vs -PPL --')
    for d in sorted(set(configs[k]['d_model'] for k in keys)):
        sub = [k for k in keys if configs[k]['d_model'] == d]
        rho = spearman([configs[k]['n_layer'] for k in sub], [-labels[k]['valid_ppl'] for k in sub])
        print(f'd={d:4d} n={len(sub):3d} rho(depth, quality)={rho:+.3f}')

    # Layer-capacity heterogeneity: spread of per-layer capacity within a config.
    print('\n-- per-layer capacity spread (coefficient of variation) --')
    cvs = []
    for k in keys:
        caps = layer_capacities(configs[k])
        cv = statistics.pstdev(caps) / statistics.mean(caps)
        cvs.append(cv)
    print('min %.4f median %.4f max %.4f' % (min(cvs), statistics.median(cvs), max(cvs)))
    print('cv vs quality rho: %+.4f' % spearman(cvs, quality))

    # Toy reorder pair exists in the panel? Check configs with the same d/n_layer but
    # differing FFN order only.
    print('\n-- duplicate (d_model, n_layer, multiset of d_inner) groups with different order --')
    groups = {}
    for k in keys + splits['final']:
        c = configs[k]
        sig = (c['d_model'], c['n_layer'], tuple(sorted(c['d_inner'])))
        groups.setdefault(sig, []).append(k)
    multi = {s: v for s, v in groups.items() if len(v) > 1}
    print('groups with identical FFN multiset:', len(multi))
    for sig, ks in list(multi.items())[:5]:
        print('  ', sig[0], sig[1], [configs[k]['d_inner'] for k in ks])


if __name__ == '__main__':
    main()
