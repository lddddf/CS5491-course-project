# Post-hoc extensions (December 2026)

These analyses extend the frozen study without changing it. The score in
`code/cb_nsc.py` is untouched, the final split is not re-run, and no threshold,
weight or convention is chosen from the numbers below. Every result here is
post-hoc and descriptive: the development split is the primary sample, the final
split is reported only as a second, already-read sample.

Scripts: `code/robustness.py` (K), `code/decompose.py` (B),
`code/sensitivity.py` (F), `code/inference.py` (H),
`code/selection_deep.py` (G), `code/synthetic_check.py` (E).
Outputs: `results/robustness.json`, `decomposition.json`, `sensitivity.json`,
`inference.json`, `selection_deep.json`, `synthetic.json`, and the matching
files under `results/tables/`.

## K. Size control on non-embedding parameters

The supplied protocol matches pairs on reported *total* parameters, which include
the adaptive embedding tables. Repeating the match on `resources[k]["nonembedding"]`
at the same 0.90 ratio gives 132 development pairs (180 with total parameters)
and 145 final pairs (185).

| split | size variable | pairs | NSC rho | NSC tau-b | CB rho | CB tau-b |
|---|---|---|---|---|---|---|
| development | total | 180 | 0.9697 | 0.6222 | 0.9756 | 0.6556 |
| development | non-embedding | 132 | 0.9697 | 0.3788 | 0.9756 | 0.4848 |
| final | total | 185 | 0.9659 | 0.3297 | 0.9778 | 0.3514 |
| final | non-embedding | 145 | 0.9659 | 0.1724 | 0.9778 | 0.2000 |

The direction survives the stricter control: CB keeps a higher pair concordance
in both splits (dev +0.106, final +0.028). The size-controlled tau-b itself drops
sharply because the non-embedding match is a harder control, so the two tau
columns are not comparable to each other.

Fixed-budget selection with caps on non-embedding parameters is less kind:

| split | cap | k | eligible | NSC regret | CB regret |
|---|---|---|---|---|---|
| development | 10M | 1 | 69 | 0.000 | 2.822 |
| development | 20M | 3 | 86 | 0.000 | 0.186 |
| final | 10M | 3 | 71 | 0.000 | 2.403 |
| final | 20M | 3 | 84 | 1.707 | 1.707 |

All other cells tie at zero. The two cells where CB helped under the total-parameter
budget do not survive the embedding-free budget; in three cells CB is now worse
(one of them tied under the total budget).
This is the clearest "when it fails" result in the extension set: the selection
advantage is tied to the budget definition, not to the ranking.

## B. Where the signal sits

Component correlations with quality (dev / final):

| component | rho (dev) | rho (final) | partial rho given log params (dev / final) |
|---|---|---|---|
| attention A | 0.9744 | 0.9778 | 0.9497 / 0.9579 |
| FFN additive | 0.9535 | 0.9506 | 0.9132 / 0.9017 |
| FFN composed | 0.9719 | 0.9709 | 0.9432 / 0.9444 |
| NSC | 0.9697 | 0.9659 | 0.9401 / 0.9325 |
| CB-NSC | 0.9756 | 0.9778 | 0.9517 / 0.9576 |
| delta (composed - additive) | -0.9454 | -0.9480 | -0.9010 / -0.8971 |

The FFN part is 74% of the score on the median architecture but nearly collinear
with the attention part: rho(FFN composed, A) = 0.996 (0.9957 final), rho(FFN
additive, A) = 0.962. On the final split the attention part alone reaches the
same rho as CB-NSC (0.9778), i.e. the replacement adds nothing there. A rank OLS
of quality on A and composed FFN gives R^2 = 0.950 (dev) and 0.957 (final); the
FFN coefficient is small on dev (+0.18) and negative on final (-0.31), which is a
collinearity artefact and is not read as evidence that FFN capacity hurts.

Reading: the score is mostly an attention/depth statistic; replacing the FFN term
changes the weight on a redundant component rather than adding information.

## F. Sensitivity to the inherited conventions

- s in {0.01, 0.02, 0.05}: CB rho 0.9756 / 0.9756 / 0.9750 (dev) and 0.9778 /
  0.9778 / 0.9791 (final); rank correlation against s = 0.02 is at least 0.9991.
  NSC rho moves a little more (0.9695 / 0.9697 / 0.9717 dev; 0.9645 / 0.9659 /
  0.9682 final) because its FFN term scales with s^2 while the composed term
  scales with s^4.
- 512 vs 1024 quadrature steps: maximum relative difference 0.0 (the composite
  rule integrates the same function to machine precision at these scales).
- Activation gain g in {0.5, 1, 2}, implemented as s_eff = g s^2 sqrt(f): the
  score changes by 9% and 30% on average, but the rank correlation with g = 1 is
  at least 0.9998 and rho moves by at most 0.0013. The unit-gain assumption is
  therefore not load-bearing for the ranking, although it does change the scale.

## H. Inference

| split | scheme | mean dRho | 95% interval |
|---|---|---|---|
| development | iid bootstrap | +0.00634 | [-0.0097, +0.0234] |
| development | width-stratified bootstrap | +0.00646 | [-0.0080, +0.0204] |
| final | iid bootstrap | +0.01259 | [-0.0021, +0.0309] |
| final | width-stratified bootstrap | +0.01230 | [-0.0006, +0.0273] |

Stratifying within width groups narrows the interval slightly; both still contain
zero. The discordant-pair counts are 5 vs 2 (dev, exact two-sided sign test
p = 0.45) and 5 vs 3 (final, p = 0.73). The pairs overlap, so the sign test is
descriptive; the bootstrap remains the reported inference.

## G. Selection detail

Oracle hit rate (fraction of 200 tie-break trials whose selected set contains the
feasible optimum) and mean regret:

| split | cap | k | NSC regret | CB regret | NSC hit | CB hit |
|---|---|---|---|---|---|---|
| development | 10M | 1 | 1.941 | 0.000 | 0.00 | 1.00 |
| development | 20M | 3 | 0.565 | 0.000 | 0.00 | 1.00 |
| final | 10M | 1 | 0.000 | 0.000 | 1.00 | 1.00 |
| final | 30M | 1 | 1.621 | 1.621 | 0.00 | 0.00 |

Every other final cell ties. The reported-parameter baseline is competitive and
better at final 30M (regret 0.000 vs 1.621). The selection gain is confined to
two development cells and is not reproduced on the final split.

## E. Synthetic grid validation

Twenty-four cells: d in {8, 16}, f/d in {1, 2, 4, 8}, s in {0.02, 0.05, 0.10};
exact capacity is the Monte Carlo mean of ln det(I + BB^T) over 200 draws.
Rank correlation with the exact ordering across the whole grid: composed 0.9974,
additive 0.9583. Within a fixed (d, s) both order the widths perfectly (1.000).
At s = 0.02 and 0.05 the additive form is perfect (1.000) and the composed form
is 0.976; at s = 0.10 the composed form is perfect and the additive form 0.976.

A trained comparison of serial vs parallel wirings is deliberately not run: with
stacked weights the two wirings are the same linearised map (maximum difference
3.5e-18 in the counterfactual check), so training would compare identical
function classes and could not separate the two scorings. The grid is the part
of the reference model that can be validated without that confound.

## What this does and does not change

- The frozen score, the final numbers and the headline claim are unchanged.
- The ranking result is robust to the size definition, to s, to the quadrature
  and to the activation gain; it is not statistically significant.
- The selection advantage is fragile: it depends on the total-parameter budget
  and does not survive the embedding-free budget.
- The decomposition explains the small effect: attention and FFN are collinear,
  and on the final split the attention part alone matches CB-NSC.
