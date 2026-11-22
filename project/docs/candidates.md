# Candidate record — three tiers, extracted from the repository

Closes **[T1.1]** (small candidate set, recorded) and supports **[T1.3]**, **[T2.1]**, **[T2.4]**.
Development split only. The submitted score is `code/cb_nsc.py` (freeze 2026-11-17T13:21:10Z,
SHA-256 `3d5363d7…`); nothing in this file is part of it.

## Provenance and limits of this record

**What exists as a repository artifact.** Four development-only scripts, with their file
timestamps, all created before the freeze:

| script | timestamp | role |
|---|---|---|
| `code/explore_data.py` | 2026-11-17 21:09:53 | structural audit, univariate correlations |
| `code/audit_pairs.py` | 2026-11-17 21:10:31 | size-controlled pair audit, feature taus |
| `code/explore_scores.py` | 2026-11-17 21:11:23 | candidate-family and diagnostic baselines |
| `code/explore_variants.py` | 2026-11-17 21:13:47 | algebraic forms inside family (c) |

Freeze 2026-11-17T13:21:10Z; development run 21:20; final run 21:21.

**What does not exist.** There is no `candidates.json`, no VCS history, and the stdout of the
original runs was not persisted. The record below is therefore a reconstruction at the level of
**what was run and why it was kept or dropped** — the definitions and the verdicts — from the
scripts themselves. The development numbers are reproduced by a **single replay** of the unchanged
scripts on 2026-11-18T19:28:55+08:00 (`results/replay_explore.txt`); they are labelled *replay*,
not *archived original*, and a replay generates a new record rather than recovering the old one.
The keep/reject verdicts do not depend on the numbers: families (a) and (b) are rejected for
structural reasons (a tuned constant, and a family already occupied by the supplied example).

---

## Tier 1 — the three mechanism families fixed in the assessed proposal

ψ_l = 3 H_l ψ_MP(d, d/H_l; s) + ψ_MP(d, d; s) + 2 ψ_MP(d, f_l; s) is the NSC per-layer term.

| family | formula | reduction limit | dev ρ / τ_ctrl (replay) | verdict | reason |
|---|---|---|---|---|---|
| (a) depth weighting | S = Σ_l w_l ψ_l with w_l = ρ^{L−1−ℓ} (geometric damping) or 1 + βℓ/(L−1) (linear boost), the two parameterisations actually run | ρ = 1 or β = 0 gives S_0 | best of family: 0.97113 / 0.6000 (ρ = 0.98); range 0.9547–0.9711 | **rejected** | Same family as the supplied positional example (a monotone function of layer index, which already covers increasing weights); needs a tuned exponent or decay ([T1.3]). No mechanism beyond a reweighting ([I1]). |
| (b) cumulative damping | S = Σ_l ψ_l / (1 + c Σ_{j<l} ψ_j) | c → 0 gives S_0 | **not implemented as written**; the closest parameter-free surrogate is family (a)'s geometric damping | **rejected** | c is a free constant with capacity units that the specification does not determine; without it the form collapses into (a) ([I1]). Disclosed as a deviation from the assessed proposal's formula. |
| (c) branch composition | S_CB = Σ_l [3 H_l ψ_MP(d, d/H_l; s) + ψ_MP(d, d; s) + ψ_MP(d, d, s²√f_l)] | f = d, s → ∞ gives S_0 (Table R1) | 0.975626 / 0.655556 (archived, frozen) | **selected** | The only candidate whose scored object is the operator the FFN branch applies in the residual space; ablation is exactly NSC. |

## Tier 2 — algebraic forms inside family (c)

| form | formula (FFN term per layer) | dev ρ / τ_ctrl (replay) | verdict | reason |
|---|---|---|---|---|
| residual-space composition (**chosen**) | ψ_MP(d, d, s²√f) | 0.97563 / 0.6556 | **kept** | Scores the branch operator acting on the residual stream; the object the block applies. |
| hidden-space composition | ψ_MP(f, f, s²√d) | 0.97129 / 0.5889 | rejected | Scores the map in the f-dimensional hidden space, not the residual space; also the lower size-controlled τ_b. |
| composition of the V→O pair as well | attention per head: 2Hψ(d, d/H) + Hψ_MP(d, d, s²√(d/H)) | 0.97327 / 0.6556 | rejected | Requires an assumption about the data-dependent attention mixing gain; changes the stated reference model (scope creep, not a better rule). |
| fused-QKV convention + composition | 3ψ_MP(d, d, s) + ψ_MP(d, d, s) + ψ_MP(d, d, s²√f) | 0.97527 / 0.6556 | rejected | Changes NSC's per-head QKV convention — a separate question about heads, not about the composition edge. |

## Tier 3 — diagnostic baselines (not candidates)

Run for sanity checks only; none is fitted, none enters the score.

| baseline | dev ρ / τ_ctrl (replay) | note |
|---|---|---|
| d_model × n_layer | 0.95118 / 0.6894 | depth–width proxy |
| d_model × n_layer × mean log f | 0.95498 / 0.6556 | depth–width–FFN proxy |
| non-embedding parameters | 0.96930 / 0.6000 | size proxy |
| projection parameters | 0.96986 / 0.6000 | size proxy |
| qkv_fused (no composition) | 0.97000 / 0.6111 | isolates the head convention |
| block_saturating | 0.96476 / 0.6667 | post-LN saturation variant |
| sum of √capacity | 0.87344 / 0.6556 | concavity stress test |
| share-weighted capacity | 0.85338 / 0.1222 | normalised variant |
| mean capacity × L | 0.96974 / 0.6222 | equals NSC by construction |
| depth damping ρ ∈ {0.8, 0.9, 0.95, 0.98} | 0.95467–0.97113 / 0.5222–0.6000 | family (a) instantiations |
| depth boost κ ∈ {0.1, 0.25, 0.5, 1.0} | 0.96985–0.97101 / 0.6333–0.6444 | family (a) instantiations |

## What this record supports

- The candidate set is small at the level that matters (three families), and the four algebraic
  forms are variations of one mechanism, not four mechanisms.
- No candidate was added after the final split was read: the final run (21:21) postdates every
  script, and no later script introduces a candidate.
- The submitted score uses no tuned constant: s = 0.02 and 512 quadrature steps are the panel
  convention, and the composition has no free parameter.
- The honest exception: family (b) was not implemented in its assessed form, and the development
  numbers for families (a) and (b) are replays, not archived originals. Both are stated rather
  than papered over; neither affects the selected mechanism.
