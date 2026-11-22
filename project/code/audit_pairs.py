"""Audit of size-controlled pairs on the development split.

For pairs with the same d_model and reported total parameters within 10%, we ask
which structural features separate the better-trained architecture from the worse.
Development split only; no final labels are read.
"""
import json
import math
import os
import statistics
import sys

STARTER = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'nsc-starter'))
sys.path.insert(0, STARTER)
from nsc import original_nsc, layer_capacities, psi_mp, resource_estimate  # noqa: E402


def ranks(v):
    order = sorted(range(len(v)), key=v.__getitem__)
    out = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and v[order[j]] == v[order[i]]:
            j += 1
        for k in order[i:j]:
            out[k] = (i + 1 + j) / 2
        i = j
    return out


def pearson(x, y):
    mx, my = statistics.mean(x), statistics.mean(y)
    dx = [a - mx for a in x]
    dy = [b - my for b in y]
    den = math.sqrt(sum(a * a for a in dx) * sum(b * b for b in dy))
    return sum(a * b for a, b in zip(dx, dy)) / den if den else float('nan')


def spearman(a, b):
    return pearson(ranks(a), ranks(b))


def tau_pairs(scores, quality, pairs):
    c = d = 0
    for i, j in pairs:
        dx = (scores[i] > scores[j]) - (scores[i] < scores[j])
        dy = (quality[i] > quality[j]) - (quality[i] < quality[j])
        if dx == 0 or dy == 0:
            continue
        if dx == dy:
            c += 1
        else:
            d += 1
    return (c - d) / (c + d) if c + d else float('nan'), c, d


base = os.path.join(STARTER, 'data')
configs = json.load(open(os.path.join(base, 'architectures.json')))
resources = json.load(open(os.path.join(base, 'resources.json')))
splits = json.load(open(os.path.join(base, 'splits.json')))
labels = json.load(open(os.path.join(base, 'development_labels.json')))

keys = splits['development']
ppl = [labels[k]['valid_ppl'] for k in keys]
quality = [-v for v in ppl]
total = [resources[k]['total'] for k in keys]
n = len(keys)
pairs_all = [(i, j) for i in range(n) for j in range(i)]
pairs = [(i, j) for i, j in pairs_all
         if configs[keys[i]]['d_model'] == configs[keys[j]]['d_model']
         and min(total[i], total[j]) / max(total[i], total[j]) >= 0.90]
print('matched pairs:', len(pairs))

# Which factors differ in these pairs?
diff_depth = sum(1 for i, j in pairs if configs[keys[i]]['n_layer'] != configs[keys[j]]['n_layer'])
diff_head = sum(1 for i, j in pairs if sorted(configs[keys[i]]['n_head']) != sorted(configs[keys[j]]['n_head']))
print('pairs differing in depth:', diff_depth, ' in head allocation:', diff_head)

print('\n-- tau on matched pairs --')
for name, fn in [('original_nsc', original_nsc),
                 ('position_example', lambda c: 0.0)]:
    if name == 'position_example':
        from nsc import position_example as pe
        fn = pe
    s = [fn(configs[k]) for k in keys]
    t, c, d = tau_pairs(s, quality, pairs)
    print(f'{name:24s} tau={t:+.4f} (c={c}, d={d})')

# Candidate structural features
feat = {}
feat['d_model'] = [configs[k]['d_model'] for k in keys]
feat['n_layer'] = [configs[k]['n_layer'] for k in keys]
feat['depth_x_width'] = [configs[k]['n_layer'] * configs[k]['d_model'] for k in keys]
feat['mean_ffn'] = [statistics.mean(configs[k]['d_inner']) for k in keys]
feat['max_ffn'] = [max(configs[k]['d_inner']) for k in keys]
feat['ffn_cv'] = [statistics.pstdev(configs[k]['d_inner']) / statistics.mean(configs[k]['d_inner']) for k in keys]
feat['ffn_last_minus_first'] = [configs[k]['d_inner'][-1] - configs[k]['d_inner'][0] for k in keys]
feat['mean_heads'] = [statistics.mean(configs[k]['n_head']) for k in keys]
feat['total_params'] = total
feat['nsc'] = [original_nsc(configs[k]) for k in keys]
feat['nsc_per_param'] = [feat['nsc'][idx] / total[idx] for idx in range(n)]
feat['proj_params'] = [resource_estimate(configs[k])['projection_parameters'] for k in keys]
feat['flops'] = [resource_estimate(configs[k])['reference_flops_per_token'] for k in keys]

print('\n-- feature tau / rho (matched pairs / all) --')
for name, s in feat.items():
    t, c, d = tau_pairs(s, quality, pairs)
    print(f'{name:22s} tau_matched={t:+.4f}  rho_all={spearman(s, quality):+.4f}')

# Look at the largest disagreements of the baseline within matched pairs.
s0 = feat['nsc']
rows = []
for i, j in pairs:
    ds = (s0[i] > s0[j]) - (s0[i] < s0[j])
    dq = (quality[i] > quality[j]) - (quality[i] < quality[j])
    if ds * dq < 0:
        rows.append((abs(ppl[i] - ppl[j]), i, j))
rows.sort(reverse=True)
print('\n-- 15 largest baseline-consistent-size disagreements --')
for _, i, j in rows[:15]:
    a, b = keys[i], keys[j]
    print(f'{a} vs {b}')
    print(f'   PPL {ppl[i]:.2f} vs {ppl[j]:.2f} | params {total[i]/1e6:.3f}M vs {total[j]/1e6:.3f}M | '
          f'd={configs[a]["d_model"]} L={configs[a]["n_layer"]} vs L={configs[b]["n_layer"]}')
    print(f'   nsc {s0[i]:.1f} vs {s0[j]:.1f} | mean f {statistics.mean(configs[a]["d_inner"]):.0f} vs '
          f'{statistics.mean(configs[b]["d_inner"]):.0f} | heads {configs[a]["n_head"]} vs {configs[b]["n_head"]}')
    print(f'   div_val {configs[a]["div_val"]} vs {configs[b]["div_val"]}')
