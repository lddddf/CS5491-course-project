# P4 / P5 / P6 — report-ready text

Closes **[T1.1] [T1.2] [T1.3] [T1.5] [T2.1] [T2.3] [T2.4]**.
Companion record: `docs/candidates.md`. Replay evidence: `results/replay_explore.txt`.
Nothing here changes the frozen score or the archived results.

---

## P4-1. `S_0` written in full (body and formula block identical)

Body sentence (replaces "The ablation restores the additive term…"):

> The ablation disables the composition at the FFN edge and nothing else. It scores the same
> configuration as

    S_0 = Σ_l [ 3 H_l ψ_MP(d, d/H_l; s) + ψ_MP(d, d; s) + 2 ψ_MP(d, f_l; s) ]        (2)

> which is original NSC term by term: three Q/K/V capacities per head, one attention output
> projection, and the two FFN matrices counted separately. On the 200 archived configurations
> (2) equals the starter's NSC to 1.8 × 10⁻¹² (164/200 bit-exact; the rest differ by summation
> order only), so the ablation removes the mechanism and nothing else.

The formula block in §2 must use exactly these symbols (no ellipsis, same subscripts).

## P4-2. §7 bullet — replace "no alternative model is fitted"

> Candidate search is bounded but not minimal, and the record is complete: three mechanism
> families were fixed in the assessed proposal; four algebraic forms of the chosen family were
> compared on development; about ten diagnostic baselines were run for sanity checks. None is
> fitted to outcomes, the submitted score contains no tuned constant, no candidate was added after
> the final split was read, and the full record — including what was not archived — is in
> `docs/candidates.md`.

## P4-3. Optional compact table for §7 (if space allows)

| family | reduction limit | dev ρ / τ_ctrl | verdict |
|---|---|---|---|
| (a) depth weighting w_ℓ = (ℓ/L)^κ or ρ^{L−ℓ} | κ = 0 / ρ = 1 → S_0 | 0.97113 / 0.6000 (best) | rejected: same family as the supplied positional example, tuned exponent [T1.3] |
| (b) cumulative damping ψ_ℓ/(1 + c Σ_{j<ℓ} ψ_j) | c → 0 → S_0 | not implemented as written | rejected: free scale constant, collapses to (a) |
| (c) branch composition ψ_b(d, f, s) | f = d, s → ∞ → S_0 | 0.975626 / 0.655556 | selected: scores the branch operator; ablation = NSC |

---

## P5-1. Directional wording — current → replacement

| location | current | replacement |
|---|---|---|
| §1 research question | "improves the ranking or selection" | "changes the ranking or selection, and whether the change is helpful" |
| §4 opening | "CB-NSC raises Spearman rho from 0.9697 to 0.9756 and the size-controlled tau-b from 0.6222 to 0.6556 … rho rises from 0.9659 to 0.9778" | "the point estimates move from ρ = 0.9697 to 0.9756 and from size-controlled τ_b = 0.6222 to 0.6556 on development, and from 0.9659 to 0.9778 and 0.3297 to 0.3514 on final" |
| §4 opening | "The supplied positional example moves rho very little … and does not improve the size-controlled statistic on the final split." | "The supplied positional example has ρ = 0.9701 on development and 0.9690 on final, close to NSC, and a lower size-controlled τ_b than NSC on the final split." |
| §4 ¶2 | "The improvement is small and not individually significant." | "The change is small and no significance is claimed." |
| §4 ¶3 | "CB-NSC fixes 5 and breaks 2 … the change is a small net correction rather than a new signal" | "CB-NSC orders five pairs that NSC does not and two the other way … the change is a small net re-ordering, not a new signal" |
| §4 selection | "CB-NSC removes the 1.94-PPL regret … the selection advantage does not transfer" | "CB-NSC reduces the 1.94-PPL regret to zero … no selection advantage is observed on the final split" |

## P5-2. Replacement §4 ¶2 and ¶3 (inference, paired counts)

> The change is small and no significance is claimed. A paired bootstrap over architectures — the
> only inferential unit available — gives Δρ = +0.0062 with a 95% interval of [−0.0105, +0.0228]
> on development and +0.0127 with [−0.0017, +0.0331] on final; both intervals include zero. The
> sign is consistent across both splits, across the all-pairs Kendall τ_b, and in the partial rank
> correlation given log reported parameters (development 0.9401 → 0.9517; final 0.9325 → 0.9576).
> Median rank displacement is 2 places on development and 1 on final, so the rule re-orders a
> minority of architectures rather than rescaling everything.

> At the pair level, of the 180 size-controlled development pairs both scores order 144 correctly;
> CB-NSC orders five that NSC does not and two the other way, and on the 185 final pairs the counts
> are 120, five and three. The rule changes the order of 7 of 180 and 8 of 185 pairs. These are
> descriptive counts, not a test: the pairs overlap (one architecture appears in several pairs), so
> a paired test on them would violate independence. For completeness, a McNemar test on the 5-versus-2
> and 5-versus-3 discordant counts gives p = 0.453 and p = 0.727, reported as nominal and
> non-inferential.

## P5-3. Sensitivity ≠ prediction, stated once in each section

§3, after the counterfactual rows:

> This is a sensitivity check, not predictive evidence: it shows that the rule responds to the
> wiring and that the additive convention does not, not that either response predicts trained
> quality.

§4, before the interpretation paragraph:

> The counterfactual's invariance is a property of the rule's construction; the predictive claim
> rests only on Tables 2–3.

## P5-4. Replace the "may reflect a re-weighting" sentence (result of P2)

> NSC and CB-NSC rank the panel at ρ = 0.984 with each other. To test whether the change is anything
> more than a down-weighting, the frozen score was compared with the parameter-free reweighting
> control S_lin (Section 2): the two differ by 2.2% of the total score on the median architecture,
> yet their rankings differ by Δρ = +0.00018 [−0.00091, +0.00154] and Δτ_b = +0.011 [0.000, +0.068].
> Under the rule fixed before the comparison, the development panel cannot separate the composition
> from the derived d-dependent reweighting, so we claim only the derived expression.

---

## P6-1. Size-controlled definition (Table 2 caption)

> Table 2. Ranking on the development and final splits (100 architectures each). Higher is better;
> ρ is average-rank Spearman against negative PPL; τ_b is Kendall. Size-controlled pairs are pairs
> with the same `d_model` and a reported-parameter ratio min/max ≥ 0.90; there are 180 such pairs on
> development and 185 on final. Pairs overlap (one architecture appears in several pairs), so the
> pair count is not an independent sample size.

## P6-2. Trigger counts visible next to the mechanism

Add to §4 ¶3 (first sentence):

> All 200 archived architectures contain an FFN pair, so the mechanism applies to 200/200 and no
> architecture is scored as if it had none; it changes the ordering of 7 of 180 development and 8 of
> 185 final size-controlled pairs.

## P6-3. Freeze record (§6, replaces the current freeze sentence)

> The frozen score module has SHA-256 3d5363d765ed8c20cf43961b2d750ed9ac3d92ea4a052e4a4c4b18ea0940aaab
> (`code/FROZEN.json`, recorded 2026-11-17T13:21:10Z). The freeze covers `code/cb_nsc.py` only;
> `mechanism_checks.py`, `analyze.py`, `controls.py` and `make_figures.py` are diagnostics outside
> the freeze and never enter the score. `run_split.py` refuses `--split final` unless the module
> hash still matches the frozen record, which is what enforces a single final run; the final results
> were produced once, at 21:21, after the freeze.

---

## Deviation declaration (English, for §7 or a footnote)

> **Deviation declaration.** Three commitments of the assessed proposal were changed rather than
> met. (i) The selection rule "prefer the option that breaks the reorder tie" is withdrawn: the
> composition rule is invariant to layer order, so the tie is not a property it can or should break
> ([I2]); the controlled example is a serial-versus-parallel wiring with an identical linearised
> map, which is the counterfactual appropriate to a serial edge ([T2.2]). (ii) The depth-weighting
> and cumulative-damping candidates are deleted rather than implemented in the submitted score
> ([I1], [T1.3]): both are monotone reweightings of the same per-layer capacity, the supplied
> positional example already occupies that family, and both need a tuned exponent, decay or scale
> constant that the specification does not determine. Where their development numbers could be
> reproduced they do not exceed the chosen rule, so the deletion does not change the ranking
> evidence. (iii) The proposal's audit of heterogeneous per-layer capacity is not carried forward as
> a reported metric, because the mechanism applies to every layer regardless of heterogeneity
> ([T2.3]) and the audit therefore no longer separates candidates. None of these deviations removes
> evidence required by the assessment: the single mechanism, its formula and ablation, the
> limiting-case construction, the mechanism checks, the ranking and selection results, the freeze
> record and the trigger counts are all reported.

---

## Acceptance checklist for this batch

| item | check |
|---|---|
| [T1.1] | three-family table with formulas, limits, dev values and reasons; tiers 2–3 in `docs/candidates.md` |
| [T1.2] | no undirected "improves/raises"; bootstrap for inference; nominal p with overlap caveat; sensitivity stated twice |
| [T1.3] | (a) rejected with the positional-example family reason |
| [T1.5] | trigger counts, freeze hash, single-run mechanism, coverage |
| [T2.1] | `S_0` complete in body and formula block |
| [T2.3] | correction kept; cross-referenced, not rewritten |
| [T2.4] | search bounded and disclosed at its actual scale |
| freeze | `cb_nsc.py` untouched; `frozen_snapshot.py --check` 200/200 |
