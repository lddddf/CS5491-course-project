"""B. Component decomposition of the score.

Splits each score into its attention part A and its FFN part (additive F_add or
composed F_comp), then asks which part carries the rank signal, how much of the
FFN signal is redundant with attention/size, and how the replacement changes the
marginal association with quality.

Post-hoc, descriptive; the score is unchanged.
"""
from __future__ import annotations

import math
import statistics

from _common import (correlation, fmt, load_split, original_nsc, psi_mp, ranks,
                     write_json, write_table)
import cb_nsc


def parts(config):
    """Attention part, additive FFN part, composed FFN part and layer count."""
    d, heads, inner = cb_nsc.layers(config)
    attention = math.fsum(3 * h * psi_mp(d, d // h) + psi_mp(d, d) for h in heads)
    f_add = math.fsum(2 * psi_mp(d, f) for f in inner)
    f_comp = math.fsum(cb_nsc.branch_capacity(d, f) for f in inner)
    return attention, f_add, f_comp, len(inner)


def residual_ranks(values, covariate):
    """Rank residual of values after a linear fit on ranks of the covariate."""
    rv, rx = ranks(values), ranks(covariate)
    mx, my = statistics.mean(rx), statistics.mean(rv)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, rv))
    den = sum((a - mx) ** 2 for a in rx)
    slope = num / den if den else 0.0
    return [b - (my + slope * (a - mx)) for a, b in zip(rx, rv)]


def ols(y, xs):
    """Two-predictor OLS on centered variables; returns coefficients and R^2."""
    n = len(y)
    my = statistics.mean(y)
    x1, x2 = xs
    m1, m2 = statistics.mean(x1), statistics.mean(x2)
    s11 = sum((a - m1) ** 2 for a in x1)
    s22 = sum((b - m2) ** 2 for b in x2)
    s12 = sum((a - m1) * (b - m2) for a, b in zip(x1, x2))
    s1y = sum((a - m1) * (c - my) for a, c in zip(x1, y))
    s2y = sum((b - m2) * (c - my) for b, c in zip(x2, y))
    det = s11 * s22 - s12 * s12
    if abs(det) < 1e-18:
        return None
    b1 = (s1y * s22 - s2y * s12) / det
    b2 = (s2y * s11 - s1y * s12) / det
    ss_res = sum((c - my - b1 * (a - m1) - b2 * (b - m2)) ** 2
                 for a, b, c in zip(x1, x2, y))
    ss_tot = sum((c - my) ** 2 for c in y)
    return {'b_attention': b1, 'b_ffn': b2, 'r2': 1 - ss_res / ss_tot if ss_tot else None}


def main():
    """Compute the component correlations and write results/decomposition.json."""
    out = {}
    for split in ('development', 'final'):
        d = load_split(split)
        keys, configs, quality = d['keys'], d['configs'], d['quality']
        A, Fa, Fc, L = [], [], [], []
        for k in keys:
            a, fa, fc, l = parts(configs[k])
            A.append(a); Fa.append(fa); Fc.append(fc); L.append(l)
        S0 = [A[i] + Fa[i] for i in range(len(keys))]
        SCB = [A[i] + Fc[i] for i in range(len(keys))]
        delta = [Fc[i] - Fa[i] for i in range(len(keys))]

        logp = [math.log(t) for t in d['total']]
        q_res = residual_ranks(quality, logp)
        rows = {
            'attention': {'rho': correlation(ranks(A), ranks(quality)),
                          'partial_rho_given_params': correlation(residual_ranks(A, logp), q_res)},
            'ffn_additive': {'rho': correlation(ranks(Fa), ranks(quality)),
                             'partial_rho_given_params': correlation(residual_ranks(Fa, logp), q_res)},
            'ffn_composed': {'rho': correlation(ranks(Fc), ranks(quality)),
                             'partial_rho_given_params': correlation(residual_ranks(Fc, logp), q_res)},
            'nsc': {'rho': correlation(ranks(S0), ranks(quality)),
                    'partial_rho_given_params': correlation(residual_ranks(S0, logp), q_res)},
            'cb': {'rho': correlation(ranks(SCB), ranks(quality)),
                   'partial_rho_given_params': correlation(residual_ranks(SCB, logp), q_res)},
            'ffn_delta': {'rho': correlation(ranks(delta), ranks(quality)),
                          'partial_rho_given_params': correlation(residual_ranks(delta, logp), q_res)},
        }
        overlaps = {
            'rho_ffn_add_vs_attention': correlation(ranks(Fa), ranks(A)),
            'rho_ffn_comp_vs_attention': correlation(ranks(Fc), ranks(A)),
            'rho_ffn_delta_vs_attention': correlation(ranks(delta), ranks(A)),
            'rho_nsc_vs_cb': correlation(ranks(S0), ranks(SCB)),
            'attention_share_of_nsc_median': statistics.median(A[i] / S0[i] for i in range(len(keys))),
            'ffn_share_of_nsc_median': statistics.median(Fa[i] / S0[i] for i in range(len(keys))),
        }
        reg = ols(ranks(quality), [ranks(A), ranks(Fc)])
        by_width = []
        for width in sorted({configs[k]['d_model'] for k in keys}):
            idx = [i for i in range(len(keys)) if configs[keys[i]]['d_model'] == width]
            q = [quality[i] for i in idx]
            by_width.append({'d_model': width, 'n': len(idx),
                             'rho_attention': correlation(ranks([A[i] for i in idx]), ranks(q)),
                             'rho_ffn_composed': correlation(ranks([Fc[i] for i in idx]), ranks(q)),
                             'rho_full_cb': correlation(ranks([SCB[i] for i in idx]), ranks(q))})
        out[split] = {'components': rows, 'overlaps': overlaps,
                      'ols_quality_on_attention_and_ffn': reg, 'by_width': by_width}

        table = [[name, fmt(r['rho']), fmt(r['partial_rho_given_params'])] for name, r in rows.items()]
        write_table(f'decomposition_{split}', ['component', 'rho', 'partial_rho_given_params'], table)

    path = write_json('decomposition.json', out)
    for split in ('development', 'final'):
        print(f'== {split} ==')
        for name, r in out[split]['components'].items():
            print(f"  {name:16s} rho={fmt(r['rho'], 4)}  partial={fmt(r['partial_rho_given_params'], 4)}")
        o = out[split]['overlaps']
        print(f"  overlap FFN_add~attention={fmt(o['rho_ffn_add_vs_attention'], 4)}  "
              f"FFN_comp~attention={fmt(o['rho_ffn_comp_vs_attention'], 4)}  "
              f"delta~attention={fmt(o['rho_ffn_delta_vs_attention'], 4)}")
        print(f"  share of NSC: attention={fmt(o['attention_share_of_nsc_median'], 3)}  "
              f"FFN={fmt(o['ffn_share_of_nsc_median'], 3)}")
        r = out[split]['ols_quality_on_attention_and_ffn']
        print(f"  OLS ranks(quality) ~ attention + composed FFN: b_att={fmt(r['b_attention'], 4)} "
              f"b_ffn={fmt(r['b_ffn'], 4)} R2={fmt(r['r2'], 4)}")
    print('\nwrote', path)


if __name__ == '__main__':
    main()
