# P1 / P3 — report-ready text and tables

Closes **[T1.4]**, **[T2.2]**, **[I1]**, **[T1.1]**.
All numbers are produced by `python project/code/mechanism_checks.py` and stored in
`project/results/mechanism_checks.json`. Nothing here changes the frozen score
(`code/cb_nsc.py` untouched; `results/frozen_scores.json` identical for 200/200).

Notation: ψ_MP(m, n, s) is the starter's MP approximation of E ln det(I + WᵀW) for a Gaussian
matrix with iid N(0, s²) entries; ψ(d, m, s) is the same quantity at the relevant dimensions;
ψ_b(d, f, s) = ψ_MP(d, d, s²√f). The panel convention s = 0.02 and 512 quadrature steps is used
throughout and is not tuned.

---

## 1. Aggregation rule (§2, replaces the one-line "add across parallel edges")

**Aggregation rule.** The score is assembled by the kind of edge that joins the scored
matrices, not by one uniform sum.

(i) **Direct sum.** Parallel maps that write into independent coordinate blocks — Q, K and V,
and each head's value block before the output projection — have independent log-volumes, so
their capacities add.

(ii) **Operator sum at a merge.** When dense maps are summed into the same d-dimensional
space, the merge is not a direct sum: the aggregate is the operator sum B = Σ_i B_i, and its
capacity must be scored once, as an operator. With independent factors the entry variances
add, f_Σ = Σ_i f_i, so the variance-matched value is ψ_MP(d, d, s²√f_Σ) — not Σ_i ψ_i.

(iii) **Composition along a serial edge.** When one matrix's output is the next matrix's input,
the scored unit is the composed map B = W2 W1, with capacity ψ_MP(d, d, s²√f).

The **residual merge is deliberately excluded**. Scoring the stream operator I + B would add
ln det(I + (I + B)ᵀ(I + B)) ≈ d ln 2 per layer at initialisation, a layer-count term of the
same order as the attention terms (≈ 355 for d = 512) that would swamp the branch structure
the heuristic compares. The score measures **branch capacity, not residual-stream operator
capacity**.

With d = d_model, L = n_layer, per-layer head counts H_l and FFN widths f_l, the rule gives

    S_CB = Σ_l [ 3 H_l ψ_MP(d, d/H_l; s) + ψ_MP(d, d; s) + ψ_MP(d, d, s²√f_l) ]      (1)

and the ablation disables the composition at the FFN edge only:

    S_0  = Σ_l [ 3 H_l ψ_MP(d, d/H_l; s) + ψ_MP(d, d; s) + 2 ψ_MP(d, f_l; s) ]       (2)

`S_0` is original NSC (bit-exact on all 200 archived configurations; 164/200 exactly equal,
maximum absolute difference 1.8 × 10⁻¹² from summation order).

---

## 2. Table 1 rows — counterfactual, dual (frozen rule and operator-sum refinement)

Setting: d = 64, one serial FFN of width 2m = 256 versus two parallel FFNs of width m = 128
whose outputs are summed; with W1 = [W1a; W1b] and W2 = [W2a | W2b] the linearised maps are
identical (max |B_wide − B_parallel| = 3.5 × 10⁻¹⁸).

| Check | s = 0.02 | s = 0.04 | s = 0.08 |
|---|---|---|---|
| Same linear map, two wirings — NSC | 1.0236 | 1.0773 | 1.1932 |
| … CB-NSC **as frozen** (ψ per branch, then add at the merge) | 1.0013 | 1.0198 | 1.1815 |
| … **operator-sum merge rule** (proposed refinement) | 1.000 | 1.000 | 1.000 |

The third row is exact at every s, not an approximation: both wirings share the variance-matched
proxy ψ_b(d, 2m). The second row is the frozen rule's aggregation failure at the merge, inside
the same surrogate family; it is not a surrogate-accuracy effect.

**Does the refinement change the project's results?** No. Every archived layer contains a single
FFN branch, so there is no parallel merge, and the operator-sum rule reduces to the frozen
per-branch term. Verified: 200/200 configurations bit-identical to `results/frozen_scores.json`
(`score_invariance` in `mechanism_checks.json`).

---

## 3. Surrogate declaration — variance-matched Gaussian, not MP of the product

**Which ensemble the closed form describes.** ψ_MP is a **variance-matched Gaussian surrogate**,
not the spectrum of the product ensemble. For B = W2W1 each entry is a sum of f products of
independent N(0, s²) factors, so E tr(B Bᵀ) = d² f s⁴ — identical to that of a Gaussian d × d
matrix with entry variance f s⁴, which fixes the surrogate's scale. The two ensembles differ at
second order:

    E tr((B Bᵀ)²) = s⁸ d² f (d² + 2 d f + 2 d + f + 3)          (product)
    E tr((G Gᵀ)²) = s⁸ d² f · f (2 d + 1)                       (matched Gaussian)
    ratio         = 1 + (d² + 2 d + 3) / (f (2 d + 1))           (= 1.2530 at d = 128, f = 256;
                                                                  1.5 at f = d; → 1 as f/d grows)

| d | f | ratio, closed form | ratio, Monte Carlo | MC N | seed | ratio SE |
|---|---|---|---|---|---|---|
| 16 | 32 | 1.2756 | 1.2805 | 800 | 20261118 | 0.0155 |
| 32 | 64 | 1.2623 | 1.2692 | 600 | 20261118 | 0.0090 |
| 64 | 128 | 1.2560 | 1.2590 | 300 | 20261118 | 0.0063 |

A product of independent Ginibre matrices is **not** Marchenko–Pastur distributed (its squared
singular values follow a free multiplicative convolution, of Fuss–Catalan type); MP is used here
as a one-moment-matched proxy, exactly as NSC itself uses MP for single matrices.

**Consequence for the evidence.** Because E tr(B Bᵀ) equals the surrogate's first-order term by
construction, the small-a agreement between the closed form and the exact Monte-Carlo mean is an
**identity at leading order, not a test**. What the Monte Carlo does constrain is the size of the
second-order correction. That correction is small where the panel lives and grows outside it:

| a = d s⁴ f | 0.17 | 0.50 | 1.00 | 2.00 |
|---|---|---|---|---|
| closed form / exact − 1, d = 8 (N = 600) | +3.57% | +5.19% | +6.12% | +6.74% |
| …, d = 16 (N = 600) | +1.82% | +3.33% | +4.22% | +4.83% |
| …, d = 32 (N = 400) | +1.87% | +3.17% | +3.93% | +4.45% |

The error grows with a and **shrinks with d** (MP becomes exact as d grows). The panel's
configurations have a = d s⁴ f ≤ 0.17 at d = 64…512, so the in-domain error is a few percent at
worst; the table is the validity boundary of the surrogate, not a property of the rule.

---

## 4. Table R1 — two reduction ratios, kept apart

**Limiting-case construction.** The composition reduces to addition, but the exact object and
the surrogate reach that limit differently and must not be reported as one column.

- **Exact matrices.** When f = d, det(BᵀB) = det(W1ᵀW1) det(W2ᵀW2) holds exactly, so as s → ∞
  the +I terms become negligible and ln det(I + BBᵀ) → ln det(W1ᵀW1) + ln det(W2ᵀW2): composition
  degenerates into addition. Square factors are required — at f = 4d the same limit gives 0.921.
- **MP proxy.** The surrogate reaches 1 only asymptotically and **from above**:
  ψ_b(d,d,s²√d) / (2 ψ_MP(d,d,s)) = 1 + 1/(2 ln(d s²) − 2) + o(1/ln).
  The exact ratio approaches 1 **from below**, as 1 − O(1/s²); the O(1/ln) offset is a property
  of the surrogate, not of the rule.

| s | exact ratio, f = d | exact ratio, f = 4d | MP proxy ratio, f = d | asymptotic 1 + 1/(2 ln(d s²) − 2) |
|---|---|---|---|---|
| 1 | — | — | 1.080328 | 1.158284* |
| 10 | — | — | 1.061014 | 1.064399 |
| 100 | 0.999733 ± 0.000257 (N = 300) | 0.921912 ± 0.000103 (N = 400) | 1.040213 | 1.040423 |
| 1000 | — | — | 1.029441 | 1.029456 |

d = 64. Exact rows: Monte Carlo of E ln det(I + BBᵀ) divided by
E ln det(I + W1W1ᵀ) + E ln det(I + W2W2ᵀ), seed 20261120. *The asymptotic form is a large-a
expansion; at s = 1 (a = 64) it is not yet accurate and is shown only to mark where it applies.
The adjudicated reference values for s = 100 are 0.999990 (f = d) and 0.920986 (f = 4d). The
Monte-Carlo estimate for f = d is 0.99973 ± 0.00026, consistent with 1 at one standard error;
for f = 4d it is 0.92191 ± 0.00010, i.e. 0.1% above the adjudicated value. The discrepancy is
below the precision at which the two estimates are meaningful and does not affect the conclusion,
which needs only that the f = 4d ratio stays near 0.92 while the f = d ratio is 1.

**What s → 0 means.** As s → 0 the composed term is not a reduction of the additive one: the
ratio tends to d s²/2 (0.0284 at d = 128, f = 512; limit 0.0256), i.e. the two rules separate.
That line is labelled **small-signal separation (not a reduction)** and is not used as a
limiting-case construction.

---

## 5. Quadrature: format first, then convergence

**Format.** The starter's `psi_mp` is a **uniform-grid composite Simpson rule in θ**
(`nsc.py` lines 28–36: h = π/steps, weights 4/2, prefactor h/3), not a Gauss-type rule on a
transformed variable. Criterion: compare the numerical value with the closed-form square-MP
Shannon transform ψ(d,d,σ) = d[2 ln((1+ρ)/2) + 2/(1+ρ) − 1], ρ = √(1 + 4σ²d).

| σ | 256 | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|---|
| 0.02 (panel) | −1.1e−15 | −1.1e−15 | −1.1e−15 | −1.1e−15 | −1.1e−15 |
| 1 | +2.2e−16 | +2.2e−16 | +2.2e−16 | +2.2e−16 | +2.2e−16 |
| 100 | −8.6e−5 | +2.1e−5 | +1.7e−5 | +3.6e−6 | +1.6e−7 |
| 10 000 | −1.1e−3 | −4.4e−4 | −1.8e−4 | −7.0e−5 | −2.5e−5 |

Error ratios per doubling at σ = 100 and 10 000 are 1.19 and 2.46 — algebraic, not spectral, and
the θ = 0 endpoint behaves like log(aθ²) once aθ² ≫ 1. **Consequence:** the 512-step rule is
machine-accurate at the panel's scale (σ = 0.02) and must not be used for large-a quantities, so
Table R1 uses the closed form for the proxy column. No re-validation of the panel numbers is
needed; the large-a check was required and is reported above.

Verification entry point: `check_quadrature_format` in `code/mechanism_checks.py`
(`mp_square` is the reference); reproduce with `python project/code/mechanism_checks.py`.

---

## 6. §3 closing paragraph — replaces "…which is the regime it is derived for"

The counterfactual also exposes a limitation of the frozen rule. The frozen score composes the
two FFN matrices but still **adds** the capacities of parallel branches at a merge; in the
two-half-width wiring it therefore returns 1.0013 at s = 0.02 and 1.1815 at s = 0.08, although
the exact branch capacity of the two wirings is identical by construction. Applying the
operator-sum rule at the merge replaces the parallel term 2ψ_b(d, m) by ψ_b(d, 2m) and makes the
ratio exactly 1 at every scale. This refinement changes **no frozen score** on this panel: every
archived layer contains a single FFN branch, hence no parallel merge. It is a statement about the
rule, not a correction to Tables 2–3.

---

## 7. Acceptance record

| Item | Result |
|---|---|
| Frozen score module SHA-256 | 3d5363d765ed8c20cf43961b2d750ed9ac3d92ea4a052e4a4c4b18ea0940aaab (unchanged) |
| Scores before/after P1+P3 | 200/200 bit-identical (`frozen_snapshot.py --check`) |
| Operator-sum rule on the panel | identical to frozen rule on 200/200 |
| Final split | not re-run |
