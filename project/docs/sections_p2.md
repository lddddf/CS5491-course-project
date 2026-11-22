# P2 — reweighting control, measured result

Closes **[T2.5]**. Status: **post-hoc diagnostic, development split only**. The frozen score is
unchanged, the final split was not read, and no constant or estimator was changed after the run.

Pre-registration: `docs/p2_preregistration.md` (written before `code/controls.py` was first run).
Measured output: `results/controls.json`. Implementation: `code/controls.py`.

---

## 1. Control definition (parameter-free)

    S_lin = A(config) + Σ_l λ(d) · 2 ψ_MP(d, f_l, s),      λ(d) = d s² / 2                (3)

`A(config)` is the non-FFN part of the frozen score (3 H_l ψ_MP(d, d/H_l; s) + ψ_MP(d, d; s)); s
and the quadrature are the panel convention. `λ` is fixed by the model width and by s — nothing is
fitted to outcomes, and no alternative value of λ was evaluated.

`S_lin` is the leading term of `S_CB` in s²: composing ψ_MP(d, d, s²√f) and re-expressing it
through the additive term gives, to leading order in s²,

    ψ_b(d, f, s) = λ(d) · 2ψ_MP(d, f, s) · [ 1 + O(s²(d + f)) ],

so `S_lin` keeps the derived d-dependence and drops only the correction inside the bracket. At the
panel's scale that bracket is not negligible — the composite-to-linear FFN ratio is 1.23 (range
1.19–1.31) and the total score differs by 2.2%. At the review's anchor configuration (d = 128,
f = 512) the exact ratio is 1.109 (linear/composite = 0.902, against 0.87 from the leading
approximation) and the total score differs by 0.49%; the panel median is larger because panel
configurations have a larger f/d ratio, which is what makes the control informative rather than
trivial.

## 2. Pre-registered decision rule (fixed before the run)

    indistinguishable  ⇔  (95% CI of Δρ contains 0 AND 95% CI of Δτ contains 0)
                          OR  |Δρ| < 0.005

Δρ = ρ(S_CB) − ρ(S_lin); Δτ = τ_b(S_CB) − τ_b(S_lin) on the size-controlled pairs. Architecture-level
paired bootstrap, 2000 replicates, seed 20261121, dev split only. Permutation tests are not part of
the decision.

## 3. Measured

| quantity | value |
|---|---|
| ρ(S_CB) | 0.975626 |
| ρ(S_lin) | 0.975446 |
| Δρ (point) | **+0.00018** |
| Δρ bootstrap mean | +0.00021 |
| Δρ 95% CI | **[−0.00091, +0.00154]** (contains 0) |
| τ_b(S_CB), size-controlled | 0.655556 |
| τ_b(S_lin), size-controlled | 0.644444 |
| Δτ (point) | +0.0111 |
| Δτ 95% CI | **[0.000, +0.068]** (contains 0 at the boundary) |
| FFN composite/linear, median (range) | 1.23 (1.19–1.31) |
| total score difference, median | 2.2% |
| n architectures / pairs | 100 / 180 |

## 4. Verdict

**indistinguishable.** Both pre-registered conditions are met: both intervals contain zero, and
|Δρ| = 1.8 × 10⁻⁴ is far below the 0.005 equivalence bound.

## 5. §4 paragraph — indistinguishable case (USE THIS ONE)

> To test whether the gain is anything more than a down-weighting of the FFN term, we compared the
> frozen score with a parameter-free reweighting control, S_lin = A + Σ_l (d s²/2)·2ψ_MP(d, f_l, s),
> which expresses the composed FFN term through the additive term with the derived weight
> λ(d) = d s²/2 and keeps the rest of the score unchanged. The two scores differ by 2.2% of the
> total score on the median development architecture (FFN-term ratio 1.23, range 1.19–1.31), yet
> they rank the panel almost identically: ρ = 0.975626 against 0.975446, Δρ = +0.00018 with a paired
> bootstrap 95% interval of [−0.00091, +0.00154], and Δτ_b = +0.011 with [0.000, +0.068] on the
> size-controlled pairs. Under the rule fixed before the comparison (both intervals contain zero, or
> |Δρ| < 0.005) the development panel cannot separate the composition rule from the derived
> d-dependent reweighting. We therefore claim only the derived expression: the composition fixes the
> weight λ(d), and this panel provides no evidence that its nonlinear correction contributes to
> ranking. The mechanism checks above are unaffected; they test the rule's construction, not its
> predictive content.

## 6. §5 limitation — indistinguishable case (USE THIS ONE)

> The development panel cannot distinguish the composition from the reweighting it implies. A
> parameter-free control that keeps λ(d) = d s²/2 and drops the nonlinear part moves Spearman ρ by
> 1.8 × 10⁻⁴ (interval crossing zero) while changing the total score by about 2%. Claims about
> graph-sensitive capacity therefore rest on the mechanism checks, not on the panel ranking; the
> ranking and selection evidence should be read as evidence for the derived weighting only.

## 7. Alternative versions — distinguishable case (NOT USED, kept for completeness)

> §4. The parameter-free reweighting control S_lin = A + Σ_l (d s²/2)·2ψ_MP(d, f_l, s) ranks the
> panel differently from the frozen score: ρ = …, Δρ = … with a paired bootstrap interval
> [ …, … ]. The composition therefore contributes beyond the derived weight, although the effect
> remains small and the final-split interval still contains zero.
>
> §5. The control is a nested approximation, not a tuned baseline, so this comparison isolates the
> nonlinear part of the rule rather than "graph versus no graph" in general.

## 8. Terminology note (added after the run, no change to the control)

The pre-registration calls `S_lin` a "first-order expansion". Precisely: it is the leading term in
s², and the retained correction is O(s²(d+f)), which at the panel's scale reaches ~20% of the FFN
term (2% of the total score). The label is an asymptotic statement, not a claim that the perturbation
is small; the measured 2.2% total-score gap is the intended size of the control.

## 9. Guardrails

- Labelling: `results/controls.json` carries `"status": "post-hoc diagnostic, development split only"`;
  the report paragraph is placed after the frozen results, not folded into them.
- Final split: not read (`"final_split_read": false`). Re-running it for a diagnostic would break the
  freeze discipline that is itself an acceptance item under [T1.5]/[T2.4], and would require a
  disclosed second final run.
- Freeze: `cb_nsc.py` untouched — SHA-256 3d5363d7…; `code/controls.py` is a separate module that
  imports `cb_nsc` and is never imported by it. `frozen_snapshot.py --check` → 200/200 bit-identical.
- No tuning: one control, one λ, one estimator, one seed, fixed before the run; the verdict was
  produced by the rule, not chosen afterwards.
