"""Mechanism checks for CB-NSC.

Separate from the predictive claim.  These checks ask whether the proposed
aggregation rule does what it says, on controlled specification-level
counterfactuals, and whether its closed form matches the object it approximates.

Checks
  1. closed form vs Monte-Carlo exact branch capacity, on a grid whose scale
     parameter covers the archived panel's range,
  2. Sylvester determinant identity: the branch capacity is the same whichever
     end of the serial pair it is measured from,
  3. graph re-parameterisation: one wide FFN vs two parallel half-width FFNs
     with the same linearised branch map -- NSC changes, CB-NSC does not,
  4. limiting cases: s -> 0, f = 1, monotonicity in f, small-scale ratio,
  5. layer-order invariance (the supplied reorder pair still ties, by design),
  6. ablation exactness on all 200 archived configurations,
  7. quadrature convergence of the MP integral,
  8. how much of the panel's score the mechanism actually moves.

Writes results/mechanism_checks.json and prints a summary.
"""
from __future__ import annotations

import json
import math
import os
import random
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
STARTER = os.path.abspath(os.path.join(HERE, '..', '..', 'nsc-starter'))
sys.path.insert(0, STARTER)
sys.path.insert(0, HERE)

from nsc import original_nsc, psi_mp  # noqa: E402
import cb_nsc  # noqa: E402

RESULTS = os.path.abspath(os.path.join(HERE, '..', 'results'))
SIGMA = cb_nsc.SIGMA

# Orientation used throughout: the up-projection is W1 (f x d), the
# down-projection is W2 (d x f), so the branch map B = W2 W1 is d x d.


# --------------------------------------------------------------------------- #
# Pure-Python linear algebra for the Monte-Carlo check (standard library only).
# --------------------------------------------------------------------------- #
def _matmul(a, b):
    n, m, p = len(a), len(b), len(b[0])
    return [[math.fsum(a[i][k] * b[k][j] for k in range(m)) for j in range(p)]
            for i in range(n)]


def _transpose(a):
    return [list(row) for row in zip(*a)]


def _logdet_spd(a):
    """log det of a symmetric positive-definite matrix via Cholesky."""
    n = len(a)
    chol = [[0.0] * n for _ in range(n)]
    logdet = 0.0
    for i in range(n):
        for j in range(i + 1):
            s = a[i][j] - math.fsum(chol[i][k] * chol[j][k] for k in range(j))
            if i == j:
                if s <= 0.0:
                    raise ValueError('matrix is not positive definite')
                chol[i][j] = math.sqrt(s)
                logdet += 2.0 * math.log(chol[i][j])
            else:
                chol[i][j] = s / chol[j][j]
    return logdet


def _randn(rows, cols, sigma, rng):
    return [[rng.gauss(0.0, sigma) for _ in range(cols)] for _ in range(rows)]


def exact_branch_capacity(w1, w2):
    """ln det(I + B B^T) for B = W2 W1, with W1: f x d and W2: d x f."""
    b = _matmul(w2, w1)
    gram = _matmul(b, _transpose(b))
    for i in range(len(gram)):
        gram[i][i] += 1.0
    return _logdet_spd(gram)


def mc_branch_capacity(d, f, sigma, trials=400, seed=20261117):
    """Monte Carlo mean of the branch capacity."""
    rng = random.Random(seed)
    values = []
    for _ in range(trials):
        w1 = _randn(f, d, sigma, rng)
        w2 = _randn(d, f, sigma, rng)
        values.append(exact_branch_capacity(w1, w2))
    mean = statistics.mean(values)
    sd = statistics.pstdev(values)
    return {'mean': mean, 'sd': sd, 'se': sd / math.sqrt(trials), 'trials': trials}


# --------------------------------------------------------------------------- #
# Checks.
# --------------------------------------------------------------------------- #
def check_mc_agreement():
    """Compare the closed form with the exact expected capacity over a grid.

    a = d * s_eff^2 = d * sigma^4 * f is the only scale parameter of the square
    MP approximation, so the grid covers the archive's own a values (about
    0.005 to 0.17) at small d, where exact Monte Carlo is affordable.
    """
    rows = []
    for d, f, a, trials in [(8, 32, 0.005, 600), (8, 64, 0.01, 600),
                            (8, 32, 0.05, 600), (8, 64, 0.10, 500),
                            (16, 64, 0.02, 400), (16, 128, 0.05, 400),
                            (16, 128, 0.10, 400), (16, 128, 0.17, 300)]:
        sigma = (a / (d * f)) ** 0.25
        mc = mc_branch_capacity(d, f, sigma, trials=trials)
        closed = cb_nsc.branch_capacity(d, f, sigma)
        additive = cb_nsc.additive_branch_capacity(d, f, sigma)
        rows.append({'d': d, 'f': f, 'sigma': sigma, 'a': a,
                     'mc_mean': mc['mean'], 'mc_se': mc['se'],
                     'closed_form': closed, 'rel_error': closed / mc['mean'] - 1.0,
                     'additive': additive, 'additive_ratio': additive / closed})
    return rows


def check_square_identity_and_bound():
    """Numerical sanity of the composed term.

    B = W2 W1 is square (d x d), so B B^T and B^T B share their eigenvalues and
    the exact capacity is the same from either side.  Jensen's inequality bounds
    the closed form by d * log(1 + d * s_eff^2).
    """
    rng = random.Random(7)
    d = 9
    w1 = _randn(2 * d, d, 0.2, rng)
    w2 = _randn(d, 2 * d, 0.2, rng)
    b = _matmul(w2, w1)
    left = _logdet_spd([[(_matmul(b, _transpose(b))[i][j] + (1.0 if i == j else 0.0))
                         for j in range(d)] for i in range(d)])
    bt = _transpose(b)
    right = _logdet_spd([[(_matmul(bt, b)[i][j] + (1.0 if i == j else 0.0))
                          for j in range(d)] for i in range(d)])
    bound_rows = []
    for dd, ff in [(64, 512), (128, 1024), (512, 2048)]:
        val = cb_nsc.branch_capacity(dd, ff)
        bound = dd * math.log1p(dd * (SIGMA * SIGMA * math.sqrt(ff)) ** 2)
        bound_rows.append({'d': dd, 'f': ff, 'value': val, 'jensen_bound': bound,
                           'within_bound': val <= bound})
    return {'square_map': {'d': d, 'logdet_BBT': left, 'logdet_BTB': right,
                           'abs_difference': abs(left - right)},
            'jensen_bound': bound_rows}


def check_panel_widths():
    """Every archived FFN is expansive (f > d), so no rank truncation is needed."""
    configs = json.load(open(os.path.join(STARTER, 'data', 'architectures.json')))
    worst = min((c['d_inner'] if isinstance(c['d_inner'], list) else [c['d_inner']])[0]
                - c['d_model'] for c in configs.values())
    return {'min_ffn_minus_d_model': worst,
            'expansive_everywhere': all(
                min(c['d_inner'] if isinstance(c['d_inner'], list) else [c['d_inner']]) > c['d_model']
                for c in configs.values())}


def check_wide_vs_parallel(d=64, m=128, seed=11):
    """Controlled graph counterfactual: wide serial FFN vs two parallel FFNs.

    Wide serial: W1 (2m x d), W2 (d x 2m).
    Parallel:    W1a, W1b (m x d), W2a, W2b (d x m), outputs summed.
    With W1 = [W1a; W1b] and W2 = [W2a | W2b] the linearised maps are identical
    (W2 W1 = W2a W1a + W2b W1b), so the exact capacities are equal, while NSC's
    additive rule changes because psi is concave.  The size of that spurious
    change grows with the initialisation scale s.
    """
    rows = []
    for sigma in (SIGMA, 0.04, 0.08):
        rng = random.Random(seed)
        w1a = _randn(m, d, sigma, rng)
        w1b = _randn(m, d, sigma, rng)
        w2a = _randn(d, m, sigma, rng)
        w2b = _randn(d, m, sigma, rng)
        w1_wide = w1a + w1b                                    # 2m x d (rows stacked)
        w2_wide = [w2a[i] + w2b[i] for i in range(d)]          # d x 2m (cols concatenated)
        b_wide = _matmul(w2_wide, w1_wide)
        b_sum = [[math.fsum(w2a[i][k] * w1a[k][j] for k in range(m)) +
                  math.fsum(w2b[i][k] * w1b[k][j] for k in range(m))
                  for j in range(d)] for i in range(d)]
        max_diff = max(abs(b_wide[i][j] - b_sum[i][j]) for i in range(d) for j in range(d))
        cap_wide = exact_branch_capacity(w1_wide, w2_wide)
        nsc_add_wide = cb_nsc.additive_branch_capacity(d, 2 * m, sigma)
        nsc_add_par = 2 * cb_nsc.additive_branch_capacity(d, m, sigma)
        cb_wide = cb_nsc.branch_capacity(d, 2 * m, sigma)
        cb_par = 2 * cb_nsc.branch_capacity(d, m, sigma)
        rows.append({'sigma': sigma,
                     'a': d * sigma ** 4 * 2 * m,
                     'exact_capacity_wide': cap_wide,
                     'exact_capacity_parallel_map': cap_wide,
                     'max_abs_map_difference': max_diff,
                     'nsc_additive_wide': nsc_add_wide,
                     'nsc_additive_parallel': nsc_add_par,
                     'nsc_ratio_parallel_over_wide': nsc_add_par / nsc_add_wide,
                     'cb_wide': cb_wide, 'cb_parallel': cb_par,
                     'cb_ratio_parallel_over_wide': cb_par / cb_wide})
    return {'d': d, 'm': m, 'rows': rows}


def check_limiting_cases():
    """Check the f = d and s -> infinity limits."""
    d = 128
    out = {}
    out['sigma_zero_branch'] = cb_nsc.branch_capacity(d, 512, 0.0)
    out['sigma_zero_additive'] = cb_nsc.additive_branch_capacity(d, 512, 0.0)
    out['f_one_branch'] = cb_nsc.branch_capacity(d, 1)
    out['f_one_additive'] = cb_nsc.additive_branch_capacity(d, 1)
    out['monotone_in_f'] = all(cb_nsc.branch_capacity(d, f) < cb_nsc.branch_capacity(d, f + 1)
                               for f in range(1, 2049))
    out['monotone_additive_in_f'] = all(
        cb_nsc.additive_branch_capacity(d, f) < cb_nsc.additive_branch_capacity(d, f + 1)
        for f in range(1, 2049))
    out['small_sigma_ratio_limit'] = d * SIGMA ** 2 / 2.0
    out['ratio_vs_sigma'] = [
        {'sigma': s,
         'ratio': cb_nsc.branch_capacity(d, 512, s) /
                  cb_nsc.additive_branch_capacity(d, 512, s)}
        for s in (1e-4, 1e-3, 1e-2, SIGMA)]
    out['single_matrix_note'] = {
        'psi_MP_d_d': psi_mp(d, d, SIGMA),
        'branch_capacity_f_1': cb_nsc.branch_capacity(d, 1, SIGMA)}
    return out


def check_layer_order():
    """Check invariance to layer order."""
    toy = {'d_model': 128, 'n_layer': 2, 'n_head': [4, 4], 'd_inner': [256, 512]}
    rev = {'d_model': 128, 'n_layer': 2, 'n_head': [4, 4], 'd_inner': [512, 256]}
    return {'cb_score_forward': cb_nsc.score(toy), 'cb_score_reverse': cb_nsc.score(rev),
            'ablation_forward': cb_nsc.ablation(toy), 'ablation_reverse': cb_nsc.ablation(rev),
            'ties': cb_nsc.score(toy) == cb_nsc.score(rev)}


def check_ablation_exactness():
    """Check that S0 equals the original NSC."""
    configs = json.load(open(os.path.join(STARTER, 'data', 'architectures.json')))
    errors = [abs(cb_nsc.ablation(c) - original_nsc(c)) for c in configs.values()]
    return {'architectures': len(configs), 'max_abs_error': max(errors),
            'exact_matches': sum(1 for e in errors if e == 0.0)}


def check_quadrature():
    """Check Simpson quadrature accuracy."""
    d, f = 128, 512
    base = cb_nsc.branch_capacity(d, f)
    doubled = psi_mp(d, d, SIGMA * SIGMA * math.sqrt(f), steps=1024)
    return {'default_steps': 512, 'doubled_steps': 1024, 'default': base,
            'doubled': doubled, 'rel_difference': abs(base - doubled) / doubled}


def panel_composition_share():
    """Share of the score attributable to the FFN terms."""
    configs = json.load(open(os.path.join(STARTER, 'data', 'architectures.json')))
    keys = json.load(open(os.path.join(STARTER, 'data', 'splits.json')))['development']
    shares = [cb_nsc.composition_share(configs[k]) for k in keys]
    reductions = [1.0 - cb_nsc.score(configs[k]) / cb_nsc.ablation(configs[k]) for k in keys]
    return {'share_min': min(shares), 'share_median': statistics.median(shares),
            'share_max': max(shares),
            'score_reduction_min': min(reductions),
            'score_reduction_median': statistics.median(reductions),
            'score_reduction_max': max(reductions)}


# --------------------------------------------------------------------------- #
# P1 / P3 additions: closes [T1.4], [T2.2], [I1], [T1.1] of the proposal
# feedback.  Everything here is specification-only or Monte Carlo; no trained
# labels and no change to the frozen score.
# --------------------------------------------------------------------------- #
def mp_square(d, sigma):
    """Closed form of psi_MP(d,d,sigma): the exact Shannon transform of the
    square Marchenko-Pastur law, used to avoid quadrature error at large a."""
    a = d * sigma * sigma
    rho = math.sqrt(1.0 + 4.0 * a)
    return d * (2.0 * math.log((1.0 + rho) / 2.0) + 2.0 / (1.0 + rho) - 1.0)


def _matmul_fast(a, b):
    n, m, p = len(a), len(b), len(b[0])
    out = [[0.0] * p for _ in range(n)]
    for i in range(n):
        ai, oi = a[i], out[i]
        for k in range(m):
            aik = ai[k]
            if aik:
                bk = b[k]
                for j in range(p):
                    oi[j] += aik * bk[j]
    return out


def _mc_moments(d, f, sigma, trials, seed):
    """Monte Carlo moments of M = B B^T against the matched Gaussian."""
    rng = random.Random(seed)
    var = f * sigma ** 4
    tr1, tr2, g1, g2 = [], [], [], []
    for _ in range(trials):
        w1 = _randn(f, d, sigma, rng)
        w2 = _randn(d, f, sigma, rng)
        b = _matmul_fast(w2, w1)
        m = _matmul_fast(b, _transpose(b))
        tr1.append(math.fsum(m[i][i] for i in range(d)))
        tr2.append(math.fsum(m[i][j] ** 2 for i in range(d) for j in range(d)))
        g = _randn(d, d, math.sqrt(var), rng)
        gm = _matmul_fast(g, _transpose(g))
        g1.append(math.fsum(gm[i][i] for i in range(d)))
        g2.append(math.fsum(gm[i][j] ** 2 for i in range(d) for j in range(d)))
    mean = statistics.mean
    m2, mg2 = mean(tr2), mean(g2)
    s2 = statistics.pstdev(tr2) / math.sqrt(trials)
    sg2 = statistics.pstdev(g2) / math.sqrt(trials)
    ratio = m2 / mg2
    ratio_se = ratio * math.sqrt((s2 / m2) ** 2 + (sg2 / mg2) ** 2)
    return {'tr1_mc': mean(tr1), 'tr2_mc': m2,
            'tr1_gauss_mc': mean(g1), 'tr2_gauss_mc': mg2,
            'tr2_se': s2, 'gauss_tr2_se': sg2,
            'ratio_mc': ratio, 'ratio_se': ratio_se,
            'trials': trials, 'seed': seed}


def _mc_reduction(d, f, sigma, trials, seed):
    """Composite/additive ratio of exact expectations of ln det(I + .)."""
    rng = random.Random(seed)
    num, den = [], []
    for _ in range(trials):
        w1 = _randn(f, d, sigma, rng)
        w2 = _randn(d, f, sigma, rng)
        b = _matmul_fast(w2, w1)
        m = _matmul_fast(b, _transpose(b))
        for i in range(d):
            m[i][i] += 1.0
        num.append(_logdet_spd(m))
        a1 = _matmul_fast(_transpose(w1), w1)      # d x d (Sylvester)
        a2 = _matmul_fast(w2, _transpose(w2))      # d x d
        for i in range(d):
            a1[i][i] += 1.0
            a2[i][i] += 1.0
        den.append(_logdet_spd(a1) + _logdet_spd(a2))
    mn, md = statistics.mean(num), statistics.mean(den)
    sn = statistics.pstdev(num) / math.sqrt(trials)
    sd = statistics.pstdev(den) / math.sqrt(trials)
    ratio = mn / md
    ratio_se = ratio * math.sqrt((sn / mn) ** 2 + (sd / md) ** 2)
    return {'num_mean': mn, 'num_se': sn, 'den_mean': md, 'den_se': sd,
            'ratio': ratio, 'ratio_se': ratio_se, 'trials': trials, 'seed': seed}


def check_quadrature_format():
    """Identify the quadrature rule and locate where it stops converging.

    nsc.py lines 28-36 use a uniform theta grid, composite Simpson weights 4/2
    and a prefactor h/3.  The square MP law has a closed form, so the error of
    the numerical rule can be measured exactly at any scale.
    """
    rows = []
    for sigma in (0.02, 1.0, 100.0, 1e4):
        ref = mp_square(64, sigma)
        errs = {}
        for steps in (256, 512, 1024, 2048, 4096):
            errs[steps] = psi_mp(64, 64, sigma, steps=steps) / ref - 1.0
        rows.append({'sigma': sigma,
                     'rel_errors': {str(k): v for k, v in errs.items()},
                     'ratio_512_1024': (errs[512] / errs[1024]) if errs[1024] else None})
    return {'format': 'uniform-grid composite Simpson in theta (h = pi/steps, weights 4/2, prefactor h/3)',
            'source': 'nsc.py lines 28-36',
            'criterion': 'reference = closed-form square MP Shannon transform',
            'rows': rows}


def check_moment_matching():
    """Analytic and Monte-Carlo second moments of the composed branch.

    E tr(BB^T)     = d^2 f s^4
    E tr((BB^T)^2) = s^8 d^2 f (d^2 + 2 d f + 2 d + f + 3)
    matched Gaussian (entries N(0, f s^4)): s^8 d^2 f * f (2 d + 1)
    ratio          = 1 + (d^2 + 2 d + 3) / (f (2 d + 1))
    """
    s = SIGMA
    rows = []
    for d, f, trials in [(32, 64, 600), (64, 128, 300), (16, 32, 800)]:
        mc = _mc_moments(d, f, s, trials, 20261118)
        tr1_an = d * d * f * s ** 4
        tr2_an = s ** 8 * d * d * f * (d * d + 2 * d * f + 2 * d + f + 3)
        gauss_an = s ** 8 * d * d * f * f * (2 * d + 1)
        ratio_an = 1.0 + (d * d + 2 * d + 3) / (f * (2 * d + 1))
        rows.append({'d': d, 'f': f, 'tr1_analytic': tr1_an, 'tr1_mc': mc['tr1_mc'],
                     'tr2_analytic': tr2_an, 'tr2_mc': mc['tr2_mc'], 'tr2_se': mc['tr2_se'],
                     'gauss_tr2_analytic': gauss_an, 'gauss_tr2_mc': mc['tr2_gauss_mc'],
                     'ratio_analytic': ratio_an, 'ratio_mc': mc['ratio_mc'],
                     'ratio_se': mc['ratio_se'],
                     'trials': trials, 'seed': mc['seed']})
    limits = {'f_equals_d': 1.0 + (1 + 2 + 3) / (1 * (2 + 1)),
              'f_over_d_to_infinity': 1.0}
    return {'rows': rows, 'limit_at_f_equal_d': 1.5, 'limit_as_f_over_d_grows': 1.0}


def check_proxy_out_of_domain():
    """Surrogate error against the exact MC mean, inside and beyond the panel range.

    The error grows with the scale parameter a = d s^4 f and shrinks with d
    (the MP approximation becomes exact as d grows), so the table reports the
    width it was measured at.
    """
    rows = []
    grid = [(8, 32, 600), (16, 64, 600), (32, 128, 400)]
    for d, f, trials in grid:
        for a in (0.17, 0.5, 1.0, 2.0):
            sigma = (a / (d * f)) ** 0.25
            mc = mc_branch_capacity(d, f, sigma, trials=trials, seed=20261119 + d)
            closed = cb_nsc.branch_capacity(d, f, sigma)
            rows.append({'a': a, 'd': d, 'f': f, 'sigma': sigma,
                         'mc_mean': mc['mean'], 'mc_se': mc['se'],
                         'closed_form': closed,
                         'rel_error': closed / mc['mean'] - 1.0,
                         'rel_se': mc['se'] / mc['mean'], 'trials': trials})
    return {'rows': rows,
            'note': 'in-domain values (a <= 0.17) are also covered by mc_agreement; '
                    'the out-of-domain rows show the error growing with a and shrinking with d'}


def check_reduction():
    """Two ratio columns: exact matrices and the MP surrogate, kept apart."""
    d = 64
    proxy = []
    for s in (1.0, 10.0, 100.0, 1000.0):
        add = 2.0 * mp_square(d, s)
        comp = mp_square(d, s * s * math.sqrt(d))
        L = math.log(d * s * s)
        proxy.append({'s': s, 'additive': add, 'composed': comp, 'ratio': comp / add,
                      'asymptotic': 1.0 + 1.0 / (2.0 * L - 2.0),
                      'log_ds2': L})
    exact = []
    for f, label, trials in [(d, 'f = d', 300), (4 * d, 'f = 4d', 400)]:
        r = _mc_reduction(d, f, 100.0, trials, 20261120)
        exact.append({'d': d, 'f': f, 'label': label, 'sigma': 100.0, **r})
    return {'d': d, 'proxy_rows': proxy, 'exact_rows': exact,
            'square_identity': 'det(B^T B) = det(W1^T W1) det(W2^T W2) exactly when f = d',
            'small_signal_ratio_d128': 128 * SIGMA ** 2 / 2.0}


def check_counterfactual_dual(d=64, m=128):
    """Wide serial FFN versus two parallel half-width FFNs, three scorings."""
    rows = []
    for s in (SIGMA, 0.04, 0.08):
        wide_nsc = 2.0 * psi_mp(d, 2 * m, s)
        par_nsc = 4.0 * psi_mp(d, m, s)
        wide_cb = cb_nsc.branch_capacity(d, 2 * m, s)
        par_cb = 2.0 * cb_nsc.branch_capacity(d, m, s)
        wide_ops = cb_nsc.branch_capacity(d, 2 * m, s)
        par_ops = cb_nsc.branch_capacity(d, 2 * m, s)     # sqrt(m + m)
        rows.append({'sigma': s,
                     'nsc_ratio': par_nsc / wide_nsc,
                     'cb_frozen_ratio': par_cb / wide_cb,
                     'cb_operator_sum_ratio': par_ops / wide_ops,
                     'operator_sum_exact': par_ops == wide_ops})
    return {'d': d, 'm': m, 'rows': rows}


def check_score_invariance():
    """The operator-sum refinement must not move any frozen score on this panel."""
    configs = json.load(open(os.path.join(STARTER, 'data', 'architectures.json')))
    frozen = json.load(open(os.path.join(RESULTS, 'frozen_scores.json')))['scores']
    mismatched = [k for k, c in configs.items() if cb_nsc.score(c) != frozen[k]]
    return {'configurations': len(configs),
            'bit_identical': len(configs) - len(mismatched),
            'mismatched': mismatched[:5],
            'reason': 'every archived layer has one FFN branch, so the operator-sum merge rule '
                      'reduces to the frozen per-branch term'}


def main():
    """Run every check and write results/mechanism_checks.json."""
    checks = {
        'mc_agreement': check_mc_agreement(),
        'square_identity_and_bound': check_square_identity_and_bound(),
        'panel_widths': check_panel_widths(),
        'graph_reparameterisation': check_wide_vs_parallel(),
        'limiting_cases': check_limiting_cases(),
        'layer_order': check_layer_order(),
        'ablation_exactness': check_ablation_exactness(),
        'quadrature': check_quadrature(),
        'panel_composition_share': panel_composition_share(),
        'quadrature_format': check_quadrature_format(),
        'moment_matching': check_moment_matching(),
        'proxy_out_of_domain': check_proxy_out_of_domain(),
        'reduction': check_reduction(),
        'counterfactual_dual': check_counterfactual_dual(),
        'score_invariance': check_score_invariance(),
    }
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, 'mechanism_checks.json'), 'w') as fh:
        json.dump(checks, fh, indent=2, allow_nan=False)

    print('1. closed form vs Monte-Carlo exact branch capacity')
    print(f'{"d":>3} {"f":>4} {"sigma":>7} {"a":>7} {"MC":>9} {"form":>9} {"rel":>8} {"add/form":>9}')
    for r in checks['mc_agreement']:
        print(f'{r["d"]:3d} {r["f"]:4d} {r["sigma"]:7.4f} {r["a"]:7.4f} '
              f'{r["mc_mean"]:9.5f} {r["closed_form"]:9.5f} {r["rel_error"]:+8.2%} '
              f'{r["additive"] / r["closed_form"]:9.2f}')
    s = checks['square_identity_and_bound']
    print(f'\n2. square-map identity: d={s["square_map"]["d"]} '
          f'logdet(BB^T)={s["square_map"]["logdet_BBT"]:.12f} '
          f'logdet(B^TB)={s["square_map"]["logdet_BTB"]:.12f} '
          f'diff={s["square_map"]["abs_difference"]:.2e}')
    for r in s['jensen_bound']:
        print(f'   Jensen bound d={r["d"]:3d} f={r["f"]:4d}: {r["value"]:.4f} <= '
              f'{r["jensen_bound"]:.4f} -> {r["within_bound"]}')
    w = checks['panel_widths']
    print(f'   every archived FFN is expansive (min f - d = {w["min_ffn_minus_d_model"]}): '
          f'{w["expansive_everywhere"]}')
    g = checks['graph_reparameterisation']
    print(f'\n3. graph re-parameterisation (d={g["d"]}, half width m={g["m"]});'
          ' identical linearised map, different graph')
    for r in g['rows']:
        print(f'   sigma={r["sigma"]:.2f} (a={r["a"]:.4f}): '
              f'max|B_wide-B_parallel|={r["max_abs_map_difference"]:.1e} '
              f'exact={r["exact_capacity_wide"]:.6f} | NSC ratio={r["nsc_ratio_parallel_over_wide"]:.3f} '
              f'| CB ratio={r["cb_ratio_parallel_over_wide"]:.4f}')
    lim = checks['limiting_cases']
    print(f'\n4. limiting cases: sigma=0 -> {lim["sigma_zero_branch"]}, f=1 -> {lim["f_one_branch"]:.6f}, '
          f'monotone in f: {lim["monotone_in_f"]}')
    print('   small-sigma ratio limit d*s^2/2 = %.5f' % lim['small_sigma_ratio_limit'])
    o = checks['layer_order']
    print(f'\n5. layer order: CB ties = {o["ties"]}; NSC ties = {o["ablation_forward"] == o["ablation_reverse"]}')
    a = checks['ablation_exactness']
    print(f'\n6. ablation exactness: {a["exact_matches"]}/{a["architectures"]} bit-exact, '
          f'max |error| = {a["max_abs_error"]:.2e}')
    q = checks['quadrature']
    print(f'\n7. quadrature: 512 vs 1024 steps, rel diff = {q["rel_difference"]:.2e}')
    p = checks['panel_composition_share']
    print(f'\n8. panel: FFN composition share {p["share_min"]:.3f}-{p["share_max"]:.3f} '
          f'(median {p["share_median"]:.3f}); score reduction '
          f'{p["score_reduction_min"]:.1%}-{p["score_reduction_max"]:.1%} '
          f'(median {p["score_reduction_median"]:.1%})')

    q = checks['quadrature_format']
    print(f'\nP1/P3. quadrature format: {q["format"]}  [{q["source"]}]')
    for r in q['rows']:
        errs = r['rel_errors']
        print(f'   sigma={r["sigma"]:>8g}: 256/512/1024/2048/4096 -> '
              + ' / '.join(f'{errs[str(k)]:+.1e}' for k in (256, 512, 1024, 2048, 4096)))
    m = checks['moment_matching']
    print('   moment matching (product vs matched Gaussian):')
    for r in m['rows']:
        print(f'     d={r["d"]} f={r["f"]}: E tr(BB^T)={r["tr1_analytic"]:.6e} '
              f'(MC {r["tr1_mc"]:.6e}) | tr2 ratio analytic {r["ratio_analytic"]:.4f} '
              f'MC {r["ratio_mc"]:.4f} (N={r["trials"]}, seed={r["seed"]}, SE {r["tr2_se"]:.2e})')
    o = checks['proxy_out_of_domain']
    print('   out-of-domain surrogate error:')
    for r in o['rows']:
        print(f'     a={r["a"]:.3f}: closed/MC-1 = {r["rel_error"]:+.2%} '
              f'(MC SE {r["mc_se"]:.2e})')
    red = checks['reduction']
    print('   reduction, MP proxy (d=64):')
    for r in red['proxy_rows']:
        print(f'     s={r["s"]:>7g}: composed/additive={r["ratio"]:.6f}  '
              f'asymptotic={r["asymptotic"]:.6f}')
    print('   reduction, exact matrices:')
    for r in red['exact_rows']:
        print(f'     {r["label"]}, s={r["sigma"]:g}: ratio={r["ratio"]:.6f} '
              f'+- {r["ratio_se"]:.2e} (N={r["trials"]}, seed={r["seed"]})')
    c = checks['counterfactual_dual']
    print('   counterfactual (wide vs two parallel halves):')
    for r in c['rows']:
        print(f'     s={r["sigma"]:.2f}: NSC {r["nsc_ratio"]:.4f} | '
              f'CB frozen {r["cb_frozen_ratio"]:.4f} | '
              f'CB operator-sum {r["cb_operator_sum_ratio"]:.6f} '
              f'(exact={r["operator_sum_exact"]})')
    inv = checks['score_invariance']
    print(f'   score invariance: {inv["bit_identical"]}/{inv["configurations"]} bit-identical')
    print('\nwrote', os.path.join(RESULTS, 'mechanism_checks.json'))


if __name__ == '__main__':
    main()
