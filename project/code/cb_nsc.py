"""Composed-Branch Neural Spectral Capacity (CB-NSC).

One mechanism, one formula.  The rule is a *path-composition* rule for the
aggregation of per-matrix capacity estimates:

    add capacities across parallel edges, compose them along serial edges.

The archived Transformer-XL/GPT-2 block contains exactly one branch whose two
dense projections are known from the specification and are applied in series
without a data-dependent operator between them: the position-wise FFN,

    x -> f(x) = W2 . act(W1 x),      W1 in R^{d x f},  W2 in R^{f x d}.

Original NSC scores that branch as two independent matrices and adds the two
estimates, 2 * psi_MP(d, f, s).  Those two estimates live in different spaces
(the f-dimensional hidden space and the d-dimensional residual space), so their
sum is not the capacity of the branch.  The branch map is B = W2 W1, a single
d x d operator whose per-entry variance is f s^4 (each entry is a sum of f
products of two independent N(0, s^2) factors).  Under the same isotropic
Marchenko-Pastur model that NSC already uses for a single matrix, the branch
capacity is therefore

    psi_branch(d, f, s) = psi_MP(d, d, s^2 * sqrt(f)).

The score is otherwise unchanged.  The ablation restores the additive term
2 * psi_MP(d, f, s) and is therefore *exactly* original NSC on every input,
which isolates the aggregation rule and nothing else.

Scope and stated assumptions (see the report for the full discussion):
  * Linearised-branch assumption: the elementwise activation is absorbed into
    the branch gain, as NSC already linearises the scored matrices.
  * Attention is left on the additive convention: Q/K/V are parallel maps from
    the same normalised input (addition is correct), and the V -> O path passes
    through the data-dependent token-mixing operator, which a
    specification-only score cannot know.  This is a documented limitation.
  * The rule is invariant to layer order, so the supplied reorder pair still
    ties under CB-NSC.  This mechanism targets serial *within-branch* edges,
    not the order of layers.

Public interface (graded):
    score(config)    -> CB-NSC, larger predicts better trained quality
    ablation(config) -> additive FFN aggregation, i.e. original NSC

Both functions are pure, deterministic, finite and label-free.
"""
from __future__ import annotations

import math
import os
import sys

# The starter directory is a sibling of this project folder.  Locate it
# robustly so the module can be imported from any working directory, including
# the starter's evaluate.py, which supplies `nsc` on sys.path already.
_HERE = os.path.dirname(os.path.abspath(__file__))
_STARTER = os.path.abspath(os.path.join(_HERE, '..', '..', 'nsc-starter'))
if os.path.isdir(_STARTER) and _STARTER not in sys.path:
    sys.path.insert(0, _STARTER)

from nsc import layer_capacities, layers, psi_mp  # noqa: E402

SIGMA = 0.02
"""Fixed initialisation convention of the archived panel (NSC panel convention)."""


def branch_capacity(d: int, f: int, sigma: float = SIGMA) -> float:
    """Capacity of the composed FFN branch map B = W2 W1, in residual space.

    B is d x d with iid entries of variance f * sigma**4 (leading order), so the
    MP approximation is evaluated at an effective scale sigma**2 * sqrt(f).
    """
    if f < 1:
        raise ValueError('FFN width must be positive')
    return psi_mp(d, d, sigma * sigma * math.sqrt(f))


def additive_branch_capacity(d: int, f: int, sigma: float = SIGMA) -> float:
    """NSC's convention for the same branch: the two matrices counted apart."""
    return 2.0 * psi_mp(d, f, sigma)


def _parts(config):
    """Validated (d_model, per-layer head counts, per-layer FFN widths)."""
    return layers(config)


def score(config) -> float:
    """CB-NSC: parallel edges add, the serial FFN pair is composed.

    S = sum_l [ 3 H_l psi(d, d/H_l; s) + psi(d, d; s) + psi(d, d; s^2 sqrt(f_l)) ]
    """
    d, heads, inner = _parts(config)
    terms = []
    for h, f in zip(heads, inner):
        terms.append(3 * h * psi_mp(d, d // h, SIGMA))   # Q, K, V: parallel
        terms.append(psi_mp(d, d, SIGMA))                # attention output projection
        terms.append(branch_capacity(d, f, SIGMA))       # composed FFN branch
    return math.fsum(terms)


def ablation(config) -> float:
    """Disable the composition only: score the FFN branch as two matrices.

    This is exactly original NSC for every configuration, so the difference
    score(config) - ablation(config) is the isolated effect of the rule.
    """
    d, heads, inner = _parts(config)
    terms = []
    for h, f in zip(heads, inner):
        terms.append(3 * h * psi_mp(d, d // h, SIGMA))
        terms.append(psi_mp(d, d, SIGMA))
        terms.append(additive_branch_capacity(d, f, SIGMA))
    return math.fsum(terms)


def branch_terms(config):
    """Per-layer (additive, composed) FFN capacities, for diagnostics."""
    d, _, inner = _parts(config)
    return [(additive_branch_capacity(d, f), branch_capacity(d, f)) for f in inner]


def composition_share(config) -> float:
    """Fraction of the additive FFN capacity retained by the composed term."""
    add = math.fsum(a for a, _ in branch_terms(config))
    comp = math.fsum(c for _, c in branch_terms(config))
    return comp / add if add else 0.0


if __name__ == '__main__':
    # Self-check on the README toy pair.  The reorder pair still ties under
    # CB-NSC: the rule is invariant to layer order, by design.
    import copy
    toy = {'d_model': 128, 'n_layer': 2, 'n_head': [4, 4], 'd_inner': [256, 512]}
    rev = copy.deepcopy(toy)
    rev['d_inner'].reverse()
    print(f'CB-NSC toy [256,512] = {score(toy):.9f}')
    print(f'CB-NSC toy [512,256] = {score(rev):.9f}')
    print(f'ablation toy          = {ablation(toy):.9f}   (original NSC)')
    print(f'composition share     = {composition_share(toy):.4f}')
