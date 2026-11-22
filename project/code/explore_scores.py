"""Scratch sweep of candidate aggregation rules on the development split.

For each candidate score we report (a) overall Spearman rho against -PPL,
(b) Kendall tau-b on the 180 size-controlled pairs, (c) top-1 selection regret
at each parameter cap. Development split only.
"""
import json
import math
import os
import statistics
import sys

STARTER = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'nsc-starter'))
sys.path.insert(0, STARTER)
from nsc import layer_capacities, original_nsc, psi_mp, resource_estimate  # noqa: E402

BASE = os.path.join(STARTER, 'data')
configs = json.load(open(os.path.join(BASE, 'architectures.json')))
resources = json.load(open(os.path.join(BASE, 'resources.json')))
splits = json.load(open(os.path.join(BASE, 'splits.json')))
labels = json.load(open(os.path.join(BASE, 'development_labels.json')))
keys = splits['development']
ppl = [labels[k]['valid_ppl'] for k in keys]
quality = [-v for v in ppl]
total = [resources[k]['total'] for k in keys]
n = len(keys)
pairs_all = [(i, j) for i in range(n) for j in range(i)]
pairs = [(i, j) for i, j in pairs_all
         if configs[keys[i]]['d_model'] == configs[keys[j]]['d_model']
         and min(total[i], total[j]) / max(total[i], total[j]) >= 0.90]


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


def metrics(name, s):
    rho = pearson(ranks(s), ranks(quality))
    c = d = 0
    for i, j in pairs:
        dx = (s[i] > s[j]) - (s[i] < s[j])
        dy = (quality[i] > quality[j]) - (quality[i] < quality[j])
        if dx == 0 or dy == 0:
            continue
        c, d = (c + 1, d) if dx == dy else (c, d + 1)
    tau = (c - d) / (c + d) if c + d else float('nan')
    reg = []
    for cap in (10e6, 20e6, 30e6, 50e6):
        pool = [i for i in range(n) if total[i] <= cap]
        best = max(pool, key=lambda i: s[i])
        reg.append(ppl[best] - min(ppl[i] for i in pool))
    print(f'{name:34s} rho={rho:+.5f} tau_m={tau:+.4f} regrets=' +
          ' '.join(f'{r:6.3f}' for r in reg))
    return rho, tau


def cfg_parts(c):
    d = c['d_model']
    L = c['n_layer']
    heads = [c['n_head']] * L if isinstance(c['n_head'], int) else list(c['n_head'])
    inner = [c['d_inner']] * L if isinstance(c['d_inner'], int) else list(c['d_inner'])
    return d, L, heads, inner


print('matched pairs', len(pairs))
metrics('nsc', [original_nsc(configs[k]) for k in keys])
metrics('d_model*n_layer', [configs[k]['d_model'] * configs[k]['n_layer'] for k in keys])
metrics('d_model*n_layer*mean_log_ffn',
        [configs[k]['d_model'] * configs[k]['n_layer'] * math.log(statistics.mean(configs[k]['d_inner']))
         for k in keys])
metrics('nonembedding_params', [resources[k]['nonembedding'] for k in keys])
metrics('projection_params', [resource_estimate(configs[k])['projection_parameters'] for k in keys])


def variant_depth_damp(rho_exp):
    out = []
    for k in keys:
        caps = layer_capacities(configs[k])
        L = len(caps)
        out.append(sum(caps[l] * (rho_exp ** (L - 1 - l)) for l in range(L)))
    return out


for p in (0.80, 0.90, 0.95, 0.98):
    metrics(f'nsc*damp^{p}', variant_depth_damp(p))


def variant_depth_boost(beta):
    out = []
    for k in keys:
        caps = layer_capacities(configs[k])
        L = len(caps)
        out.append(sum(caps[l] * (1 + beta * l / (L - 1 if L > 1 else 1)) for l in range(L)))
    return out


for b in (0.1, 0.25, 0.5, 1.0):
    metrics(f'nsc*(1+{b}*l/L)', variant_depth_boost(b))


def variant_ffn_compose():
    out = []
    for k in keys:
        d, L, heads, inner = cfg_parts(configs[k])
        s = 0.0
        for h, f in zip(heads, inner):
            s += 3 * h * psi_mp(d, d // h) + psi_mp(d, d)
            # branch map B = W2 W1, per-entry variance f*sigma^4
            s += psi_mp(d, d, sigma=(f * 0.02 ** 4) ** 0.5)
        out.append(s)
    return out


metrics('ffn_composed', variant_ffn_compose())


def variant_qkv_fused():
    out = []
    for k in keys:
        d, L, heads, inner = cfg_parts(configs[k])
        out.append(sum(3 * psi_mp(d, d) + psi_mp(d, d) + 2 * psi_mp(d, f) for f in inner))
    return out


metrics('qkv_fused', variant_qkv_fused())


def variant_norm_block():
    """Saturating block map: d*log(1+g/(1+g)), g=exp(psi/d)-1."""
    out = []
    for k in keys:
        s = 0.0
        for psi in layer_capacities(configs[k]):
            d = configs[k]['d_model']
            g = math.expm1(psi / d)
            s += d * math.log1p(g / (1 + g))
        out.append(s)
    return out


metrics('block_saturating', variant_norm_block())


def variant_share():
    """Each layer's share of total capacity times d*log(1+g)."""
    out = []
    for k in keys:
        d = configs[k]['d_model']
        caps = layer_capacities(configs[k])
        tot = sum(caps)
        out.append(sum(d * math.log1p(math.expm1(p / d)) * p / tot for p in caps))
    return out


metrics('share_weighted', variant_share())


def variant_sqrt():
    out = []
    for k in keys:
        caps = layer_capacities(configs[k])
        out.append(sum(math.sqrt(p) for p in caps))
    return out


metrics('sum_sqrt_capacity', variant_sqrt())


def variant_depth_avg_times_L():
    out = []
    for k in keys:
        caps = layer_capacities(configs[k])
        s = sum(caps) / len(caps)
        out.append(s * len(caps) ** 1.0)
    return out


metrics('mean_cap*L', variant_depth_avg_times_L())

# Correlations among candidate scores (redundancy check)
