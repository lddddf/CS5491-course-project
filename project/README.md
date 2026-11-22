# CB-NSC — Path-Composed Capacity for Neural Spectral Capacity

*Repository entry point: [../README.md](../README.md). This file documents the project itself.*

Course project, CS5491 (2026/27 Semester A), Group G024 — Liu Yang, Liu Defu, Sun Bohan.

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
  proposal/proposal.pdf          revised one-page proposal (assessed version + feedback response)
  proposal/proposal.html         source of the PDF
  report/milestone_report.pdf    4-page milestone report draft
  report/Milestone_Report.docx   editable version of the same draft
  report/milestone_report.html   source of the PDF
  code/
    cb_nsc.py                    score and ablation behind the starter interface  <- frozen
    mechanism_checks.py          Table 1 / Figure 1 checks (Monte Carlo, counterfactuals)
    run_split.py                 runs nsc-starter/evaluate.py and archives the JSON
    freeze.py                    records frozen choices + score-module hash
    analyze.py                   builds all tables and analysis.json from the evaluator output
    make_figures.py              builds Figures 1-3
    timing.py                    cold and warm scoring cost
    explore_data.py, audit_pairs.py, explore_scores.py, explore_variants.py
                                 development-time records of how the method was chosen
  results/                       evaluator JSON, analysis.json, mechanism checks, tables/*.md|csv
  figures/                       Figures 1-3 (200 dpi PNG)
  docs/                          document builders (HTML/DOCX) and PDF page-number stamping
```

## Reproduce

All commands are run from the repository root (`project/` is this folder). The starter is only
read, never modified.

```sh
cd nsc-starter
python check_starter.py                      # starter integrity checks (unchanged)
python ../project/code/run_split.py --split development
python ../project/code/mechanism_checks.py
python ../project/code/analyze.py
python ../project/code/make_figures.py
python ../project/code/timing.py

# only after the freeze:
python ../project/code/freeze.py
python ../project/code/run_split.py --split final
python ../project/code/analyze.py            # adds the final tables
```

Equivalent one-liners with the starter's own interface:

```sh
python evaluate.py --split development --student ../project/code/cb_nsc.py --output dev.json
python evaluate.py --split final       --student ../project/code/cb_nsc.py --output final.json
```

`run_split.py --split final` refuses to run if `code/cb_nsc.py` no longer matches
`code/FROZEN.json`. The frozen hash is
`3d5363d765ed8c20cf43961b2d750ed9ac3d92ea4a052e4a4c4b18ea0940aaab`; the final split was run once
after the freeze (see `results/final_run.json` for the timestamp, hardware and command).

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
