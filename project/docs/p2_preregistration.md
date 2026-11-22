# P2 pre-registration — written before running the control

Closes **[T2.5]**. Status: post-hoc diagnostic, **development split only**; the frozen score and
the final split are untouched.

Timestamp of this file: 2026-11-18, before `code/controls.py` was executed for the first time.
The rule below is fixed now; the numbers are filled in afterwards in `docs/sections_p2.md`.
No constant, no estimator and no control family may be changed after seeing the result.

## Control definition (fixed)

    S_lin = A(config) + Σ_l λ(d) · 2 ψ_MP(d, f_l, s),      λ(d) = d s² / 2       (3)

where `A(config)` is the non-FFN part of the frozen score (Q/K/V, attention output projection)
and `s = 0.02`, 512 quadrature steps. `S_lin` is the first-order (small-a) expansion of `S_CB`:
ψ_MP(d, d, s²√f) = d² s⁴ f + O(a²) and 2ψ_MP(d, f, s) = 2 d f s² + O(s⁴), so λ(d)·2ψ_MP
reproduces the composite FFN term to leading order.

Zero free parameters: λ is fixed by d and by the panel's s; nothing is fitted to outcomes.
No alternative value of λ is evaluated. `S_CB` is the frozen `cb_nsc.score` (unchanged).

## Statistics (fixed)

- Δρ = ρ(S_CB) − ρ(S_lin) on the 100 development architectures, against negative validation PPL.
- Δτ = τ_b(S_CB) − τ_b(S_lin) on the size-controlled pairs of the same split
  (same d_model, total parameters within 10%).
- Architecture-level paired bootstrap: resample the 100 architectures with replacement,
  2000 replicates, seed 20261121; recompute both statistics on each replicate and take differences.
  Size-controlled pairs are rebuilt inside each replicate.
- The permutation test is not part of this decision (it answers a different question).

## Decision rule (single criterion, fixed)

    indistinguishable  ⇔  (95% CI of Δρ contains 0 AND 95% CI of Δτ contains 0)
                          OR  |Δρ| < 0.005

where |Δρ| is the point estimate on the full development split. Otherwise: distinguishable.

## Pre-written interpretation

- **Indistinguishable.** The report must state that the development panel cannot separate the
  composition rule from the derived d-dependent reweighting, and that the claim is limited to the
  derived expression (3). The wording may not describe the result as "approaching significance",
  "trending positive", or evidence that the graph sensitivity contributes.
- **Distinguishable.** The report states the direction and magnitude of Δρ and Δτ, and notes that
  `S_lin` is a nested approximation rather than a tuned baseline, so the comparison measures the
  nonlinear part of the rule, not "graph versus no graph" in general.

Either way the conclusion stays inside the evidence: no significance claim (the final-split
bootstrap intervals already contain zero).
