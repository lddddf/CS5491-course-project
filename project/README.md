# CB-NSC — Path-Composed Capacity for Neural Spectral Capacity

Course project, CS5491 (2026/27 Semester A), Group G024 — Liu Yang, Liu Defu, Sun Bohan.

This folder is self-contained: it does **not** modify `nsc-starter/`. Everything here was
produced for the milestone: the revised one-page proposal, the milestone report draft, the
score implementation, the evaluation runs, the mechanism checks, and the tables/figures.

## The mechanism in one formula

Original NSC adds a Marchenko–Pastur capacity estimate for every scored matrix. Addition is
correct across parallel branches but not along a serial edge. The position-wise FFN is the one
serial pair of specification-known dense maps whose two ends both live in the residual space:

```
x -> W2 act(W1 x),    W1: f x d,  W2: d x f,     B = W2 W1  (d x d)
```

NSC scores it as `2 psi_MP(d, f, s)` — one capacity in the f-dimensional hidden space plus one
in the d-dimensional residual space. CB-NSC scores the composed operator instead:

```
S_CB = sum_l [ 3 H_l psi_MP(d, d/H_l; s) + psi_MP(d, d; s) + psi_MP(d, d; s^2 sqrt(f_l)) ]
S_0  = sum_l [ 3 H_l psi_MP(d, d/H_l; s) + psi_MP(d, d; s) + 2 psi_MP(d, f_l; s) ]   # = original NSC
```

`S_0` is the ablation and is bit-exact original NSC on all 200 archived configurations. The rule
adds across parallel edges and composes along serial edges; nothing else in NSC changes.

## Headline results (frozen implementation, one development run and one final run)

| | development (100) | final (100) |
|---|---|---|
| Original NSC, Spearman rho | 0.9697 | 0.9659 |
| CB-NSC, Spearman rho | **0.9756** | **0.9778** |
| Original NSC, size-controlled tau-b | 0.6222 | 0.3297 |
| CB-NSC, size-controlled tau-b | **0.6556** | **0.3514** |
| Bootstrap 95% interval for the rho change | [-0.0105, +0.0228] | [-0.0017, +0.0331] |
| Best-selection regret, dev 10M / k=1 | 1.941 -> 0.000 | 0.000 -> 0.000 |

The improvement is consistent in sign across both splits, both rank statistics and the partial
correlation given log parameters, but it is **not individually significant**: the bootstrap
interval includes zero. The final split is an architecture holdout inside one archive, not an
independent benchmark. The report says this explicitly; a careful small effect is the result we
claim, not a significant one.

Mechanism checks (Table 1 of the report): the closed form reproduces the exact Monte-Carlo branch
capacity within ±3% over the panel's scale range, while the additive term is 10–52x larger; two
graph wirings with an identical linearised map are scored identically by CB-NSC (ratio 1.0013) and
differently by NSC (1.024).

## Layout

```
project/
  code/
    cb_nsc.py                    score and ablation behind the starter interface  <- frozen
    mechanism_checks.py          Table 1 / Figure 1 checks (Monte Carlo, counterfactuals)
    run_split.py                 runs nsc-starter/evaluate.py and archives the JSON
    freeze.py                    records frozen choices + score-module hash
    analyze.py                   builds all tables and analysis.json from the evaluator output
    make_figures.py              builds Figures 1-3
    timing.py                    cold and warm scoring cost
    robustness.py                non-embedding size control and fixed-budget selection (K)
    decompose.py                 attention/FFN decomposition of the score (B)
    sensitivity.py               sensitivity to s, quadrature and activation gain (F)
    inference.py                 iid and width-stratified bootstrap; exact sign test (H)
    selection_deep.py            oracle hit rate and precision of fixed-budget selection (G)
    synthetic_check.py           synthetic grid validation of the capacity unit (E)
    explore_data.py, audit_pairs.py, explore_scores.py, explore_variants.py
                                 development-time records of how the method was chosen
  results/                       evaluator JSON, analysis.json, mechanism checks,
                                 robustness/decomposition/sensitivity/inference/
                                 selection_deep/synthetic JSON, tables/*.md|csv
  figures/                       Figures 1-3 (200 dpi PNG)
  docs/                          document builders (HTML/DOCX), extensions.md,
                                 PDF page-number stamping
```

## Environment

- Python 3.9 or newer, 64-bit, CPU only; no GPU, no network access.
- Scoring, evaluation, analysis and **every number in the report** use only the
  Python standard library.
- Regenerating the figures needs matplotlib 3.5+ (`requirements.txt`); it is not
  needed to reproduce a reported number.
- No data download: the archived panel is in `nsc-starter/data/` and is only read.

## Reproduce

Run from the repository root. Commands are shown as if you are inside
`nsc-starter/`; `project/` is this folder. The starter is never modified.

| Command (inside `nsc-starter/`) | Writes | Expected output | Runtime* |
|---|---|---|---|
| `python check_starter.py` | — | starter checks pass, exit 0 | < 1 s |
| `python ../project/code/run_split.py --split development` | `results/development_results.json` | prints the development rho/tau | 1.3 s |
| `python ../project/code/mechanism_checks.py` | `results/mechanism_checks.json` | 15 named checks printed | 126 s |
| `python ../project/code/analyze.py` | `results/analysis.json`, `results/tables/*` | ranking and selection tables | 1.9 s |
| `python ../project/code/controls.py` | `results/controls.json` | S_lin control and its intervals | 1.3 s |
| `python ../project/code/frozen_snapshot.py --check` | - | 200/200 scores bit-identical | 0.5 s |
| `python ../project/code/make_figures.py` | `figures/fig1_mechanism.png`, `fig2_rank.png` | figures written | 3.3 s |
| `python ../project/code/timing.py` | `results/timing.json` | cold/warm ms per architecture | 1.2 s |
| `python ../project/code/verify.py` | — | `ALL CHECKS PASSED` | 2.7 s |
| `python ../project/code/robustness.py` | `results/robustness.json` | non-embedding control | 3.0 s |
| `python ../project/code/decompose.py` | `results/decomposition.json` | attention/FFN split | 0.9 s |
| `python ../project/code/sensitivity.py` | `results/sensitivity.json` | convention sweep | 3.9 s |
| `python ../project/code/inference.py` | `results/inference.json` | iid and stratified intervals | 2.7 s |
| `python ../project/code/selection_deep.py` | `results/selection_deep.json` | oracle hit rate, precision | 1.2 s |
| `python ../project/code/synthetic_check.py` | `results/synthetic.json` | 24-cell grid validation | 4.0 s |

\* measured on the development machine, one core, Python 3.11; times exclude
`pip install`.

The final split was run once, after the freeze:

```sh
python ../project/code/freeze.py
python ../project/code/run_split.py --split final
python ../project/code/analyze.py            # adds the final tables
```

`run_split.py --split final` refuses to run if `code/cb_nsc.py` no longer matches
`code/FROZEN.json`. The frozen hash is
`3d5363d765ed8c20cf43961b2d750ed9ac3d92ea4a052e4a4c4b18ea0940aaab`; the timestamp,
hardware and command are in `results/final_run.json`. Do not re-run it: every
post-hoc script reads the archived JSON instead.

Equivalent one-liners with the starter's own interface:

```sh
python evaluate.py --split development --student ../project/code/cb_nsc.py --output dev.json
python evaluate.py --split final       --student ../project/code/cb_nsc.py --output final.json
```

## Post-hoc extensions (December 2026)

Six additional analyses, listed with their scripts and full numbers in
`docs/extensions.md`. They are post-hoc and descriptive: the frozen score is not
touched and the final split is not re-run.

```sh
cd nsc-starter
python ../project/code/robustness.py         # non-embedding size control
python ../project/code/decompose.py          # attention vs FFN components
python ../project/code/sensitivity.py        # s, quadrature, activation gain
python ../project/code/inference.py          # stratified bootstrap, sign test
python ../project/code/selection_deep.py     # oracle hit rate, precision
python ../project/code/synthetic_check.py    # synthetic grid validation
```

Headline outcomes: the ranking direction survives a size control on
non-embedding parameters, but the selection advantage does not (CB is worse in
three of the sixteen cells); the FFN part is 74% of the score but nearly collinear
with attention (rho = 0.996), and on the final split attention alone matches
CB-NSC; the ranking is insensitive to s in {0.01, 0.02, 0.05}, to 512 vs 1024
quadrature steps, and to an activation gain of 0.5 or 2 (rank correlation at
least 0.9998); the width-stratified bootstrap interval still contains zero; and a
24-cell synthetic grid orders the exact composed capacity at rho = 0.997 with the
composed form against 0.958 with the additive form.

## Scope and caveats

- Pure CPU Python 3.9+, standard library only; about 3.2 ms per architecture cold, the same as NSC.
- The archived block is post-LN (`pre_lnorm=false`); the branch is linearised and the activation is
  absorbed into its gain, as NSC already linearises scored matrices.
- Attention is left additive: Q/K/V are parallel maps from the same normalised input, and the
  V→O path passes through the data-dependent attention mixing, which a specification-only score
  cannot know. Documented limitation, not a hidden assumption.
- The rule is invariant to layer order, so the supplied `[256, 512]` vs `[512, 256]` reorder pair
  still ties. The controlled counterfactual is serial vs parallel wiring instead.
- The panel has one outcome per architecture, no seeds and no training protocol; size control is a
  restricted pair statistic, not a causal control.
- The mechanism removes 45–90% of the NSC score, so CB-NSC is dominated by attention and depth
  terms. The result should not be read as "FFN capacity is irrelevant"; it says the additive
  convention overstates it in this heuristic.
