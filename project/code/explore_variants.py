"""Variant sweep around the composed-branch rule (development split).

V1: NSC (baseline)
V2: compose the FFN pair only (proposed)
V3: compose FFN pair and the V->O pair (attention mixing treated as identity)
V4: compose the two FFN factors in the hidden space (symmetric closed form check)
V5: replace each per-head QKV triple by one fused map (no head split)
"""
import json
import math
import os
import statistics
import sys

STARTER = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'nsc-starter'))
sys.path.insert(0, STARTER)
from nsc import layer_capacities, original_nsc, psi_mp  # noqa: E402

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
pairs = [(i, j) for i in range(n) for j in range(i)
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
        reg.append(ppl[max(pool, key=lambda i: s[i])] - min(ppl[i] for i in pool))
    print(f'{name:26s} rho={rho:+.5f} tau_m={tau:+.4f} regrets=' + ' '.join(f'{r:6.3f}' for r in reg))


def parts(c):
    d = c['d_model']
    L = c['n_layer']
    heads = [c['n_head']] * L if isinstance(c['n_head'], int) else list(c['n_head'])
    inner = [c['d_inner']] * L if isinstance(c['d_inner'], int) else list(c['d_inner'])
    return d, L, heads, inner


s = 0.02


def v1(c):
    return original_nsc(c)


def v2(c):
    d, L, heads, inner = parts(c)
    out = 0.0
    for h, f in zip(heads, inner):
        out += 3 * h * psi_mp(d, d // h) + psi_mp(d, d)
        out += psi_mp(d, d, s * s * math.sqrt(f))
    return out


def v3(c):
    d, L, heads, inner = parts(c)
    out = 0.0
    for h, f in zip(heads, inner):
        # Q,K parallel; V->(mixing)->O serial pair composed; heads add
        out += 2 * h * psi_mp(d, d // h) + h * psi_mp(d, d, s * s * math.sqrt(d / h))
        out += psi_mp(d, d, s * s * math.sqrt(f))
    return out


def v4(c):
    d, L, heads, inner = parts(c)
    out = 0.0
    for h, f in zip(heads, inner):
        out += 3 * h * psi_mp(d, d // h) + psi_mp(d, d)
        out += psi_mp(f, f, s * s * math.sqrt(d))
    return out


def v5(c):
    d, L, heads, inner = parts(c)
    out = 0.0
    for h, f in zip(heads, inner):
        out += 3 * psi_mp(d, d) + psi_mp(d, d)
        out += psi_mp(d, d, s * s * math.sqrt(f))
    return out


def v6(c):
    d, L, heads, inner = parts(c)
    out = 0.0
    for h, f in zip(heads, inner):
        out += 3 * h * psi_mp(d, d // h) + psi_mp(d, d)
        out += 2 * psi_mp(d, f)
    # reweight FFN composition fraction only partially: half-log unit
    return out


print('pairs', len(pairs))
metrics('V1 nsc', [v1(configs[k]) for k in keys])
metrics('V2 compose ffn', [v2(configs[k]) for k in keys])
metrics('V3 compose ffn+vo', [v3(configs[k]) for k in keys])
metrics('V4 compose hidden side', [v4(configs[k]) for k in keys])
metrics('V5 fused qkv + compose', [v5(configs[k]) for k in keys])

print('\n-- per-config FFN composition share --')
shares = []
for k in keys:
    c = configs[k]
    d, L, heads, inner = parts(c)
    add = sum(2 * psi_mp(d, f) for f in inner)
    comp = sum(psi_mp(d, d, s * s * math.sqrt(f)) for f in inner)
    shares.append(comp / add)
print('share min %.3f median %.3f max %.3f' % (min(shares), statistics.median(shares), max(shares)))
