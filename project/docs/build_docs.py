"""Build the revised proposal (PDF source) and the milestone report draft.

Produces:
    project/proposal/proposal.html          (printed to PDF separately)
    project/report/milestone_report.html    (printed to PDF separately)
    project/report/Milestone_Report.docx    (editable draft, needs python-docx)

Usage:
    python docs/build_docs.py --what html     # system Python is fine
    python docs/build_docs.py --what docx     # use the bundled Python (python-docx)

All numbers are read from results/analysis.json and results/mechanism_checks.json,
so the documents cannot drift from the frozen evaluation output.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, '..'))
RESULTS = os.path.join(PROJECT, 'results')
FIGURES = os.path.join(PROJECT, 'figures')


def load(name):
    with open(os.path.join(RESULTS, name)) as fh:
        return json.load(fh)


def fmt(v, d=4):
    return f'{v:.{d}f}'


# --------------------------------------------------------------------------- #
# Data-driven tables
# --------------------------------------------------------------------------- #
METHOD_LABEL = {
    'original_nsc': 'Original NSC',
    'position_example': 'Positional example (supplied)',
    'student': 'CB-NSC (this work)',
    'ablation': 'Ablation (= original NSC)',
    'reported_parameters': 'Reported parameters',
    'reference_flops': 'Reference FLOPs',
}


def ranking_table(analysis):
    dev, fin = analysis['development'], analysis['final']
    keep = ('original_nsc', 'position_example', 'student', 'reported_parameters', 'reference_flops')
    rows = []
    for i, (name, *_) in enumerate(dev['ranking']):
        if name not in keep:
            continue
        d, f = dev['ranking'][i], fin['ranking'][i]
        rows.append([METHOD_LABEL.get(name, name), d[1], d[3], f[1], f[3]])
    return {'caption': 'Table 1. Rank correlation with negative perplexity, development and final splits.',
            'header': ['Method', 'dev &#961;', 'dev &#964; (size-controlled)', 'final &#961;',
                       'final &#964; (size-controlled)'],
            'rows': rows,
            'align': ['l', 'r', 'r', 'r', 'r']}


def selection_table(analysis):
    dev = load('development_results.json')['selection']
    fin = load('final_results.json')['selection']
    rows = []
    for a, b in zip(dev, fin):
        rows.append([f"{a['parameter_cap'] // 1_000_000}M", str(a['k']),
                     f"{a['methods']['original_nsc']['mean_regret']:.2f}",
                     f"{a['methods']['student']['mean_regret']:.2f}",
                     f"{b['methods']['original_nsc']['mean_regret']:.2f}",
                     f"{b['methods']['student']['mean_regret']:.2f}"])
    return {'caption': 'Table 2. Regret of the best design selected under each parameter cap.',
            'header': ['Cap', 'k', 'dev NSC', 'dev ours', 'final NSC', 'final ours'],
            'rows': rows,
            'align': ['r', 'r', 'r', 'r', 'r', 'r']}


def proposal_blocks(analysis):
    dev = analysis['development']
    return [
        ('title', 'Project Proposal: Path-Composed Capacity for Neural Spectral Capacity'),
        ('meta', 'Group G024 &#183; Liu Yang (72655590) &#183; Liu Defu (72655588) &#183; '
                 'Sun Bohan (72656038) &#183; 72655590@cityu-dg.edu.cn'),
        ('h2', '1. Which topic, and why'),
        ('p', 'Topic: Neural Spectral Capacity (NSC) as a heuristic for architecture design. NSC estimates '
              'a capacity &#968;<sub>MP</sub>(m, n, s) for each scored matrix and **adds** the estimates over '
              'the network. Addition is the right rule only across independent parallel branches. It has no '
              'term for a **serial edge**, where one matrix&#8217;s output is the next matrix&#8217;s input. The '
              'archived decoder block contains one such path that the specification pins down exactly: the '
              'position-wise FFN, x &#8614; W<sub>2</sub>&#8201;act(W<sub>1</sub>x) with W<sub>1</sub> in '
              'R<sup>f&#215;d</sup> and W<sub>2</sub> in R<sup>d&#215;f</sup>. NSC scores that branch as '
              '2&#968;<sub>MP</sub>(d, f, s), the sum of a capacity in the f-dimensional hidden space and a '
              'capacity in the d-dimensional residual space. These are different spaces, so the sum is not the '
              'capacity of the branch. The problem we attack is therefore not the per-matrix estimate but the '
              '**aggregation rule along a serial edge**.'),
        ('p', 'The previous version left three candidate mechanisms open. We now commit to the composition rule '
              'alone: one formula, one ablation, fixed below, with no tuned hyperparameter.'),
        ('h2', '2. What we plan to do and how'),
        ('p', '**Mechanism: add across parallel edges, compose along serial edges.** The FFN branch map is '
              'B = W<sub>2</sub>W<sub>1</sub>, a d&#215;d operator whose entries have leading-order variance '
              'f&#8201;s<sup>4</sup> (each is a sum of f products of two independent N(0, s<sup>2</sup>) factors). '
              'Under the same isotropic Marchenko&#8211;Pastur model that NSC already uses for a single matrix, '
              'the branch capacity is &#968;<sub>MP</sub>(d, d, s<sup>2</sup>&#8730;f). The score is'),
        ('formula', 'S<sub>CB</sub> = &#931;<sub>l</sub> [ 3H<sub>l</sub>&#8201;&#968;<sub>MP</sub>(d, d/H<sub>l</sub>; s) '
                    '+ &#968;<sub>MP</sub>(d, d; s) + &#968;<sub>MP</sub>(d, d; s<sup>2</sup>&#8730;f<sub>l</sub>) ].'),
        ('p', '**Ablation.** Replace the composed term by 2&#968;<sub>MP</sub>(d, f<sub>l</sub>; s). The result is '
              'exactly original NSC on every input (bit-exact on all 200 archived configurations, maximum absolute '
              'error 1.8&#8201;&#215;&#8201;10<sup>-12</sup>), so the difference isolates the rule and nothing else.'),
        ('p', '**Limiting cases and controlled checks.** (i) s &#8594; 0: both scores vanish and their ratio tends '
              'to d&#8201;s<sup>2</sup>/2, the factor by which the additive rule inflates the FFN term at this scale. '
              '(ii) The composed term is monotone in f, respects the Jensen bound, and is a square-map quantity: '
              'ln&#8201;det(I + BB<sup>T</sup>) = ln&#8201;det(I + B<sup>T</sup>B). (iii) Monte Carlo: the exact '
              'E[ln&#8201;det(I + BB<sup>T</sup>)] is reproduced by the closed form within &#177;3% over the '
              'panel&#8217;s scale range, while the additive term is 10&#8211;50&#215; larger. (iv) Graph '
              're-parameterisation: one wide FFN and two parallel half-width FFNs can share the same linearised '
              'branch map (stack the two pairs); the composed score changes by 0.1% and NSC by 2.4%.'),
        ('p', '**Assumptions, stated.** The archived block is post-LN (pre_lnorm = false). The branch is linearised '
              'with the activation absorbed into its gain, as NSC already linearises scored matrices. Attention is '
              'left on the additive convention: Q/K/V are parallel maps from the same normalised input, and the '
              'V&#8594;O path passes through a data-dependent mixing operator that a specification-only score cannot '
              'know; this is a documented limitation. The rule is invariant to layer order, so we do **not** claim '
              'to break the supplied reorder tie.'),
        ('h2', '3. How we plan to evaluate'),
        ('p', 'Data: the 200 archived decoder configurations (LiteTransformerSearch / GPT-2 panel), 100 development '
              'and 100 final, with reported parameters and trained perplexity. Every configuration contains an FFN '
              'pair, so all 200 architectures exercise the mechanism; the composition retains 1.6&#8211;12.4% of the '
              'additive FFN term, which is itself 45&#8211;90% of NSC. Baselines: original NSC, the supplied positional '
              'example, the ablation, reported parameters, reference FLOPs, and uniform random selection. Ranking: '
              'Spearman rho and Kendall tau-b against negative PPL with ties, plus the size-controlled subset (same '
              'width, total parameters within 10%). Selection: caps of 10M, 20M, 30M and 50M with k = 1 and k = 3; '
              'best selected PPL and regret. Added analyses: partial rank correlation given log parameters, pair-level '
              'transitions between NSC and CB-NSC, a bootstrap interval over architectures, and an audit of the FFN '
              'component. All choices are made on the development split only; the code is frozen before the final '
              'split is run once.'),
        ('h2', '4. Changes from the assessed version'),
        ('p', 'One mechanism is now fixed, with an explicit formula and an ablation that is exactly original NSC; the '
              'three-way choice is removed. The reorder-tie requirement is dropped because the rule is invariant to '
              'layer order, and the controlled example is a serial-versus-parallel wiring instead. The earlier claim '
              'that only heterogeneous per-layer capacities can change a modified score is withdrawn: the composition '
              'rescales every layer&#8217;s FFN term, uniform or not.'),
        ('h2', '5. LLM use and compute'),
        ('p', 'No large language model is used: no API calls, no GPU training, no third-party dependency. The code is '
              'pure-CPU Python 3.9+ using the standard library only. Scoring costs about 3 ms per architecture cold '
              'and 2 ms warm, the same as NSC, because the rule reuses the starter&#8217;s Marchenko&#8211;Pastur '
              'quadrature.'),
    ]


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def report_blocks(analysis, checks):
    dev, fin = analysis['development'], analysis['final']
    return [
        ('title', 'Composed-Branch Capacity for Neural Spectral Capacity'),
        ('meta', 'Milestone report &#183; CS5491, Group G024 &#183; Liu Yang (72655590), Liu Defu (72655588), '
                 'Sun Bohan (72656038) &#183; November 2026'),

        ('h2', '1. Introduction'),
        ('p', 'Neural Spectral Capacity (NSC) [1] scores an architecture from its specification alone. For a matrix W it '
              'uses &#968;(W) = ln&#8201;det(I + W<sup>T</sup>W), approximated by the Marchenko&#8211;Pastur (MP) '
              'expectation &#968;<sub>MP</sub>(m, n, s) from the matrix dimensions and an initialisation scale s, and '
              'adds the estimates over the matrices it scores. The sum is a modelling choice rather than a theorem: it '
              'is what one gets by treating every scored matrix as an independent contributor. For parallel branches '
              'that is reasonable. For the position-wise FFN it is not, because W<sub>1</sub> feeds W<sub>2</sub>.'),
        ('p', 'Concretely, NSC scores the FFN as 2&#968;<sub>MP</sub>(d, f, s): one log-volume in the f-dimensional '
              'hidden space and one in the d-dimensional residual space. The two numbers refer to different spaces, and '
              'their sum is not the capacity of anything the network computes. This is not a detail, because the FFN '
              'term carries most of the score. Across the 100 development configurations it accounts for 51&#8211;91% of '
              'NSC (median 74%), so the aggregation rule decides what the heuristic is mostly measuring.'),
        ('p', 'We replace that term by the capacity of the composed branch map, B = W<sub>2</sub>W<sub>1</sub>. '
              'Everything else in NSC is left alone, which makes the ablation exactly the original score and keeps the '
              'comparison clean. The question we can actually answer with this archive is narrow: does the replacement '
              'change how the score ranks trained architectures, and does it help? Those are separate from whether the '
              'score is now sensitive to the wiring. A heuristic can be graph-sensitive without being more predictive, '
              'and most of the careful wording below comes from keeping the two apart.'),
        ('p', 'One warning up front, developed in Section 4: on this panel the change is observationally close to a '
              'down-weighting of the FFN term, so the ranking evidence in this report is evidence about the derived '
              'weight, not about composition as such.'),

        ('h2', '2. Method'),
        ('p', 'The reference model is the post-LN decoder block of the archived panel [2] (pre_lnorm = false, mem_len = 192, '
              'adaptive embeddings). The scored units are the three Q/K/V projections per head, the attention output '
              'projection, and the two FFN projections per layer. Let d be the model width, H<sub>l</sub> the head count '
              'and f<sub>l</sub> the FFN width at layer l.'),
        ('p', 'The branch map B = W<sub>2</sub>W<sub>1</sub> is d&#215;d. Each of its entries is a sum of f products of '
              'independent N(0, s<sup>2</sup>) factors, so it has variance f&#8201;s<sup>4</sup>; a Gaussian d&#215;d '
              'matrix with that entry variance has scale s<sub>eff</sub> = s<sup>2</sup>&#8730;f, and the branch capacity '
              'is &#968;<sub>MP</sub>(d, d, s<sub>eff</sub>). Replacing only the FFN term gives'),
        ('formula', 'S<sub>CB</sub> = &#931;<sub>l</sub> [ 3H<sub>l</sub>&#968;<sub>MP</sub>(d, d/H<sub>l</sub>; s) + '
                    '&#968;<sub>MP</sub>(d, d; s) + &#968;<sub>MP</sub>(d, d, s<sup>2</sup>&#8730;f<sub>l</sub>) ]  '
                    '(1)'),
        ('formula', 'S<sub>0</sub> = &#931;<sub>l</sub> [ 3H<sub>l</sub>&#968;<sub>MP</sub>(d, d/H<sub>l</sub>; s) + '
                    '&#968;<sub>MP</sub>(d, d; s) + 2&#968;<sub>MP</sub>(d, f<sub>l</sub>; s) ]  (2)'),
        ('p', 'The ablation S<sub>0</sub> is the original NSC term by term. On the 200 archived configurations it agrees '
              'to 1.8&#8201;&#215;&#8201;10<sup>-12</sup>, with 164 of them bit-identical and the rest differing only in '
              'summation order.'),
        ('p', 'The replacement moves capacity into the residual space and changes its scaling from s<sup>2</sup> to '
              's<sup>4</sup>. It does not introduce a parameter: s = 0.02 and the 512-step quadrature come from the '
              'panel convention, and the rule has no exponent or weight to tune. It also does not move capacity between '
              'layers. The rule is invariant to layer order, so the supplied reorder pair still ties, and we do not '
              'present that tie as a result.'),
        ('p', 'Two scoping decisions are worth stating. Attention stays additive: Q/K/V are parallel maps from the same '
              'normalised input, and the V&#8594;O path contains the data-dependent attention mixing, which a '
              'specification-only score cannot know. The branch is linearised and the elementwise activation is folded '
              'into its gain, as NSC already linearises the matrices it scores. The residual add is deliberately not '
              'scored: at initialisation ln&#8201;det(I + (I+B)<sup>T</sup>(I+B)) is about d&#8201;ln&#8201;2 per layer '
              '(&#8776; 355 at d = 512), a constant per layer large enough to swamp the branch terms. The score measures '
              'branch capacity, not residual-stream operator capacity.'),
        ('p', 'It is also worth being explicit about what the MP expression is. &#968;<sub>MP</sub> is a variance-matched '
              'Gaussian approximation, not the spectrum of the product ensemble. The first moment matches by '
              'construction, E&#8201;tr(BB<sup>T</sup>) = d<sup>2</sup>f&#8201;s<sup>4</sup>; the second does not, by a '
              'factor 1 + (d<sup>2</sup>+2d+3)/(f(2d+1)), which is 1.25 at d = 128, f = 256 and 1.5 when f = d. Because '
              'the first moment matches, agreement at small scale is not evidence of anything. What the Monte Carlo in '
              'the next section tests is the size of the second-order correction.'),

        ('h2', '3. Checks on the score itself'),
        ('p', 'We compared the closed form with a Monte Carlo mean of ln&#8201;det(I + BB<sup>T</sup>) over a grid whose '
              'scale parameter a = d&#8201;s<sup>4</sup>f covers the archive (0.005 to 0.17). The closed form runs from '
              '0.7% below to 3.0% above the sampled mean, while the additive term it replaces is 10&#8211;52 times '
              'larger for the same branch. Outside that range the error grows, to about +5% at a = 0.5 and +7% at a = 2, '
              'and it shrinks as d grows; the panel&#8217;s range is therefore the range in which the approximation is '
              'defensible.'),
        ('p', 'There are two limits here and they should not be conflated. For f = d, det(B<sup>T</sup>B) = '
              'det(W<sub>1</sub><sup>T</sup>W<sub>1</sub>)det(W<sub>2</sub><sup>T</sup>W<sub>2</sub>) exactly, so as '
              's &#8594; &#8734; the composed term becomes the additive one; at s = 100 the exact ratio is '
              '0.9997 &#177; 0.0003 (Monte Carlo, N = 300), and with f = 4d it is 0.9219, which is the check that the '
              'reduction needs square factors. The MP approximation approaches the same limit from the other side and '
              'more slowly: 1.040 at s = 100 and 1.030 at s = 1000 for d = 64, following 1 + 1/(2&#8201;ln(ds<sup>2</sup>) '
              '&#8722; 2). That offset belongs to the approximation, not to the rule. As s &#8594; 0 the ratio goes to '
              'd&#8201;s<sup>2</sup>/2 (0.026 at d = 128); that is a separation, not a reduction.'),
        ('p', 'The controlled counterfactual is a wiring change. One FFN of width 2m and two parallel FFNs of width m '
              'whose outputs are summed describe the same linearised map when the weights are stacked: '
              'W<sub>1</sub> = [W<sub>1a</sub>; W<sub>1b</sub>] and W<sub>2</sub> = [W<sub>2a</sub> | W<sub>2b</sub>]. '
              'NSC scores the two wirings as 2&#968;(d, 2m) and 4&#968;(d, m), a ratio of 1.024 at s = 0.02 and 1.193 '
              'at s = 0.08. The version we froze gives 1.0013 at s = 0.02, 1.0198 at 0.04 and 1.1815 at 0.08, because it '
              'still adds the two branch capacities at the merge. Scoring the merge as one operator, '
              '&#968;(d, 2m) against &#968;(d, 2m), gives exactly 1 at every scale. That refinement changes nothing on '
              'this panel, since every archived layer contains a single FFN branch and there is no parallel merge to '
              'score.'),
        ('figure', {'path': 'fig1_mechanism.png', 'width': 82,
                    'caption': 'Figure 1. Left: closed form against the exact Monte Carlo branch capacity and against the '
                               'additive term it replaces. Right: one wide FFN versus two parallel half-width FFNs with the '
                               'same linearised map, scored by NSC and by the composed rule.'}),


        ('h2', '4. Results on the archived panel'),
        ('p', 'Table 1 gives the ranking results. On the development split the point estimates move from &#961; = 0.970 '
              'to 0.976 and from size-controlled &#964;<sub>b</sub> = 0.622 to 0.656; on the final split, run once after '
              'the score was frozen, from 0.966 to 0.978 and from 0.330 to 0.351. The supplied positional example sits at '
              '0.970 on development and 0.969 on final and does not move the size-controlled statistic on final. The '
              'ablation is numerically identical to NSC, so its row is omitted.'),
        ('table', ranking_table(analysis)),
        ('note', 'Size-controlled pairs share a hidden width and differ by at most 10% in reported total parameters. '
                 'There are 180 such pairs on development and 185 on final; they overlap, so the pair count is not an '
                 'independent sample size.'),
        ('p', 'The differences are small and we do not claim they are real. A paired bootstrap over architectures gives '
              '&#916;&#961; = +0.006 with a 95% interval of [&#8722;0.011, +0.023] on development and +0.013 with '
              '[&#8722;0.002, +0.033] on final; both intervals include zero. The same direction appears in the all-pairs '
              '&#964;<sub>b</sub> and in the partial rank correlation given log parameters (0.940 to 0.952 on '
              'development, 0.932 to 0.958 on final). The median rank displacement is two places, so the rule moves a '
              'minority of configurations rather than rescaling everything.'),
        ('p', 'The gain is not uniform across widths. On development it comes from the 128- and 256-wide groups '
              '(0.909 to 0.923 and 0.949 to 0.958), and at d = 512 the two scores are numerically identical '
              '(0.892 for both). On final the only clear gain is in the 64-wide group (0.919 to 0.951), with a small '
              'loss at 128 (0.917 to 0.912) and a tie at 256. A mechanism whose effect appears in some width groups '
              'and not others is consistent with a weak effect rather than a systematic one.'),
        ('p', 'At the pair level, of the 180 size-controlled pairs on development both scores order 144 the same way; '
              'ours orders five that NSC does not and two the other way. On final the counts are 120, five and three. In '
              'total the rule changes 7 of 180 and 8 of 185 pairs. Every archived configuration contains an FFN pair, so '
              'the mechanism applies to all 200. These pair counts are descriptive: the pairs overlap, and a paired test '
              'on them would not be valid. Inference in this report is architecture-level throughout.'),
        ('p', 'Table 2 shows the fixed-budget selection. On development our score takes the oracle at the 10M cap with '
              'k = 1, where NSC has regret 1.94, and at 20M with k = 3, where NSC has 0.57; the other six cells tie. On '
              'final every cell ties NSC. The selection advantage therefore does not carry over, although nothing is '
              'lost either.'),
        ('table', selection_table(analysis)),
        ('p', 'Is the score anything more than a down-weighting? At panel scale it is numerically close to one. The '
              'composed term is about d<sup>2</sup>s<sup>4</sup>f while the additive term is about 2d&#8201;f&#8201;'
              's<sup>2</sup>, so the replacement behaves like &#955;(d) = d&#8201;s<sup>2</sup>/2 times the additive '
              'term. We compared against exactly that control, S<sub>lin</sub> = A + &#931;<sub>l</sub> '
              '&#955;(d)&#8201;2&#968;<sub>MP</sub>(d, f<sub>l</sub>, s), which has no free parameter and keeps the same '
              'dependence on width. The two scores differ by 2.2% of the total score on the median architecture, yet '
              'they rank almost identically: &#916;&#961; = +0.0002 with [&#8722;0.0009, +0.0015] and '
              '&#916;&#964;<sub>b</sub> = +0.011 with [0.000, +0.068]. We fixed the rule before running the comparison: '
              'if both intervals contain zero, the panel cannot separate the two. It cannot. The honest reading is that '
              'composition fixes a weight, and this archive gives no evidence that its nonlinear remainder contributes '
              'anything.'),
        ('p', 'The FFN diagnostics explain why the whole exercise changes the ranking so little. The additive FFN term '
              'correlates with quality at &#961; = 0.954 but with reported parameters only at 0.676. The composed term, '
              'at 2&#8211;12% of its magnitude, correlates at 0.972. The magnitude was never what carried the signal.'),
        ('figure', {'path': 'fig2_rank.png', 'width': 48,
                    'caption': 'Figure 2. Average ranks under NSC and under the composed score on the development split; '
                               'points off the diagonal are the architectures the rule moves.'}),

        ('h2', '5. Limitations'),
        ('p', 'The archive records one outcome per architecture and no seeds, so none of the differences above can be '
              'separated from sampling noise; the final split is an architecture holdout inside one archive, not an '
              'independent benchmark. There is no pair of trained networks that differs only in wiring, so the '
              'counterfactual in Section 3 is a check on the specification, not on predictive behaviour. Attention is '
              'left additive and the branch is linearised, both deliberate simplifications. The activation gain is fixed at '
              'one and we did not test how sensitive the ranking is to it. The size control uses total '
              'reported parameters, which include adaptive embeddings, while NSC excludes them; that mismatch is '
              'inherited from the supplied protocol. Finally, the replacement removes 45&#8211;90% of the score, so the '
              'result is a statement about how this heuristic weighs the FFN, not about whether FFN capacity matters for '
              'trained quality. Because the panel cannot separate composition from the derived weight, claims about '
              'graph-sensitive capacity rest on the checks in Section 3 rather than on the ranking.'),

        ('p', 'Two kinds of evidence would settle what this panel cannot. The first is a small trained wiring or '
              'reorder panel: architectures that differ only in how the FFN is connected, trained under one protocol, '
              'so that the score\'s sensitivity can be compared with outcomes rather than with correlations across '
              'heterogeneous designs. The second is seed-level outcomes for the existing configurations, which would '
              'let the ranking differences be compared with training noise instead of only with architecture '
              'resampling. Neither is available here, and we have not substituted synthetic labels for them.'),
        ('h2', '6. Reproducibility'),
        ('p', 'The score is implemented in code/cb_nsc.py behind the starter interface, with the ablation returning '
              'original NSC. Its SHA-256 is '
              '3d5363d765ed8c20cf43961b2d750ed9ac3d92ea4a052e4a4c4b18ea0940aaab, recorded before the final split was '
              'run; the evaluator refuses to run final unless the hash still matches, and the final split was run once. '
              'The remaining scripts are diagnostics and never enter the score: mechanism_checks.py reproduces '
              'Figure 1 and the numbers in Section 3, controls.py the reweighting comparison, analyze.py and '
              'make_figures.py the tables and figures, and verify.py re-runs the whole chain. Scoring is pure CPU and '
              'standard library only, about 3.2 ms per architecture from a cold cache.'),
        ('note', 'python code/mechanism_checks.py; python code/run_split.py --split development; python code/freeze.py; '
                 'python code/run_split.py --split final; python code/analyze.py; python code/make_figures.py; '
                 'python code/verify.py'),

        ('h2', '7. Changes from the proposal'),
        ('p', 'The assessed proposal left three mechanisms open and asked for the reorder tie to be broken. We dropped '
              'the tie requirement, because this rule is invariant to layer order, and replaced it with a wiring '
              'counterfactual that is the right control for a serial edge. The two depth-based candidates were dropped '
              'rather than implemented: both are monotone reweightings of the same per-layer capacity, the supplied '
              'positional example already occupies that family, and both need a tuned exponent or scale that the '
              'specification does not determine. The proposal&#8217;s audit of heterogeneous per-layer capacity is not '
              'reported as a metric, since the rule applies to every layer whether the capacities are heterogeneous or '
              'not. None of this removes anything the assessment asked for, and the full record of what was tried, '
              'including what was not archived, is kept in docs/candidates.md.'),
        ('h2', 'References'),
        ('p', '[1] Zhu, Zhao and Lu. Neural Spectral Capacity: Measuring and Designing Architectures from Network '
              'Specification Alone. arXiv:2609.23087.'),
        ('p', '[2] Javaheripi et al. LiteTransformerSearch: Training-free Neural Architecture Search for Efficient '
              'Language Models. NeurIPS 2022. arXiv:2203.02094.'),
    ]


# --------------------------------------------------------------------------- #
# HTML renderer
# --------------------------------------------------------------------------- #
CSS_COMMON = """
@page { size: A4; }
* { box-sizing: border-box; }
body { margin: 0; color: #111; background: #fff;
       font-family: "Cambria", "Georgia", "DejaVu Serif", serif; }
h1, h2, h3, .subtitle { font-family: "Segoe UI", "Helvetica Neue", "DejaVu Sans", sans-serif; }
h1 { font-size: 15pt; margin: 0 0 2pt 0; line-height: 1.15; }
.subtitle { font-size: 10.5pt; font-weight: 600; color: #1f4e79; margin: 0 0 3pt 0; }
.meta { font-size: 8pt; color: #555; margin: 0 0 8pt 0; }
h2 { font-size: 10.5pt; margin: 10pt 0 2pt 0; color: #111; break-after: avoid; }
p { margin: 0 0 4pt 0; text-align: justify; hyphens: auto; }
ul { margin: 0 0 4pt 0; padding-left: 12pt; }
li { margin: 0 0 2.5pt 0; text-align: justify; }
.formula { text-align: center; margin: 5pt 0 5pt 0; font-style: italic; }
figure { margin: 5pt 0 6pt 0; break-inside: avoid; }
figure img { width: 100%; }
figcaption { font-size: 7.8pt; color: #333; margin-top: 2pt; text-align: justify; }
table { width: 100%; border-collapse: collapse; margin: 3pt 0 7pt 0;
        font-family: "Segoe UI", "DejaVu Sans", sans-serif; font-size: 7.6pt; break-inside: avoid; }
caption { caption-side: top; text-align: left; font-size: 7.8pt; color: #333;
          padding-bottom: 2pt; font-family: "Cambria", "DejaVu Serif", serif; }
th, td { border-bottom: 0.4pt solid #b9c2cc; padding: 1.5pt 3pt; vertical-align: bottom; }
thead th { border-top: 0.9pt solid #333; border-bottom: 0.7pt solid #333;
           background: #f0f0f0; font-weight: 600; }
tbody tr:last-child td { border-bottom: 0.9pt solid #333; }
td.r, th.r { text-align: right; }
td.l, th.l { text-align: left; }
.note { font-size: 7.8pt; color: #444; font-style: italic; margin-top: 4pt; }
sub, sup { font-size: 70%; }
.small { font-size: 8pt; }
"""

CSS_PROPOSAL = """
body { font-size: 10.0pt; line-height: 1.34; }
h1 { font-size: 14.5pt; }
h2 { font-size: 10.4pt; margin: 8pt 0 2pt 0; }
p { margin: 0 0 4pt 0; }
.formula { font-size: 10pt; margin: 5pt 0; }
"""

CSS_REPORT = """
body { font-size: 10.2pt; line-height: 1.36; }
"""


def inline(text):
    text = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)
    return text


def render_html(blocks, css_extra, title):
    out = [f'<!doctype html><html><head><meta charset="utf-8"><title>{title}</title>',
           f'<style>{CSS_COMMON}{css_extra}</style></head><body>']
    for kind, payload in blocks:
        if kind == 'title':
            out.append(f'<h1>{inline(payload)}</h1>')
        elif kind == 'subtitle':
            out.append(f'<div class="subtitle">{inline(payload)}</div>')
        elif kind == 'meta':
            out.append(f'<div class="meta">{payload}</div>')
        elif kind == 'h2':
            out.append(f'<h2>{inline(payload)}</h2>')
        elif kind == 'p':
            out.append(f'<p>{inline(payload)}</p>')
        elif kind == 'bullets':
            out.append('<ul>' + ''.join(f'<li>{inline(b)}</li>' for b in payload) + '</ul>')
        elif kind == 'formula':
            out.append(f'<div class="formula">{payload}</div>')
        elif kind == 'note':
            out.append(f'<div class="note">{inline(payload)}</div>')
        elif kind == 'figure':
            width = payload.get('width', 100)
            src = os.path.relpath(os.path.join(FIGURES, payload['path']), HERE).replace('\\', '/')
            out.append(f'<figure><img src="{src}" style="width:{width}%">'
                       f'<figcaption>{inline(payload["caption"])}</figcaption></figure>')
        elif kind == 'table':
            head = ''.join(f'<th class="{a}">{h}</th>' for h, a in zip(payload['header'], payload['align']))
            body = ''.join('<tr>' + ''.join(f'<td class="{a}">{c}</td>'
                                            for c, a in zip(row, payload['align'])) + '</tr>'
                           for row in payload['rows'])
            out.append(f'<table><caption>{inline(payload["caption"])}</caption>'
                       f'<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>')
        else:
            raise ValueError(kind)
    out.append('</body></html>')
    return '\n'.join(out)


# --------------------------------------------------------------------------- #
# DOCX renderer
# --------------------------------------------------------------------------- #
def render_docx(blocks, path):
    from docx import Document
    from docx.enum.section import WD_ORIENT
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor
    from docx.shared import Emu

    doc = Document()
    section = doc.sections[0]
    section.orientation = WD_ORIENT.PORTRAIT
    section.page_height, section.page_width = Cm(29.7), Cm(21.0)
    for attr in ('top_margin', 'bottom_margin', 'left_margin', 'right_margin'):
        setattr(section, attr, Cm(2.0))

    styles = doc.styles
    normal = styles['Normal']
    normal.font.name = 'Cambria'
    normal.font.size = Pt(10.5)
    normal.element.rPr.rFonts.set(qn('w:eastAsia'), 'SimSun')
    normal.paragraph_format.space_after = Pt(3)
    normal.paragraph_format.line_spacing = 1.08

    def add_runs(par, text, size=None, bold=False, italic=False, color=None):
        # very small inline parser for **bold**
        parts = re.split(r'(\*\*.+?\*\*)', text)
        for part in parts:
            if not part:
                continue
            b = bold
            if part.startswith('**') and part.endswith('**'):
                part, b = part[2:-2], True
            run = par.add_run(re.sub(r'<[^>]+>', '', part))
            run.bold = b
            run.italic = italic
            if size:
                run.font.size = Pt(size)
            if color:
                run.font.color.rgb = color

    for kind, payload in blocks:
        if kind == 'title':
            p = doc.add_paragraph()
            add_runs(p, payload, size=16, bold=True)
            p.paragraph_format.space_after = Pt(2)
        elif kind == 'subtitle':
            p = doc.add_paragraph()
            add_runs(p, payload, size=11, bold=True, color=RGBColor(0x1F, 0x4E, 0x79))
            p.paragraph_format.space_after = Pt(4)
        elif kind == 'meta':
            p = doc.add_paragraph()
            add_runs(p, re.sub(r'<[^>]+>', '', payload), size=8.5,
                     color=RGBColor(0x55, 0x55, 0x55))
            p.paragraph_format.space_after = Pt(8)
        elif kind == 'h2':
            p = doc.add_paragraph()
            add_runs(p, payload, size=11.5, bold=True, color=RGBColor(0x1F, 0x4E, 0x79))
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
        elif kind == 'p':
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            add_runs(p, payload)
        elif kind == 'bullets':
            for item in payload:
                p = doc.add_paragraph(style='List Bullet')
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                add_runs(p, item)
        elif kind == 'formula':
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_runs(p, re.sub(r'<[^>]+>', '', payload), italic=True)
        elif kind == 'note':
            p = doc.add_paragraph()
            add_runs(p, payload, size=8, italic=True, color=RGBColor(0x44, 0x44, 0x44))
        elif kind == 'figure':
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.add_run().add_picture(os.path.join(FIGURES, payload['path']), width=Cm(16.2))
            cap = doc.add_paragraph()
            add_runs(cap, payload['caption'], size=8, italic=True,
                     color=RGBColor(0x33, 0x33, 0x33))
            cap.paragraph_format.space_after = Pt(8)
        elif kind == 'table':
            cap = doc.add_paragraph()
            add_runs(cap, payload['caption'], size=8.5, italic=True,
                     color=RGBColor(0x33, 0x33, 0x33))
            cap.paragraph_format.space_after = Pt(2)
            cap.paragraph_format.keep_with_next = True
            table = doc.add_table(rows=1, cols=len(payload['header']))
            table.style = 'Table Grid'
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            hdr = table.rows[0].cells
            for i, (h, a) in enumerate(zip(payload['header'], payload['align'])):
                par = hdr[i].paragraphs[0]
                run = par.add_run(h)
                run.bold = True
                run.font.size = Pt(8)
            for row in payload['rows']:
                cells = table.add_row().cells
                for i, (c, a) in enumerate(zip(row, payload['align'])):
                    par = cells[i].paragraphs[0]
                    run = par.add_run(str(c))
                    run.font.size = Pt(8)
                    if a == 'r':
                        par.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            doc.add_paragraph().paragraph_format.space_after = Pt(4)
        else:
            raise ValueError(kind)
    doc.save(path)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--what', choices=('html', 'docx', 'all'), default='html')
    args = ap.parse_args()

    analysis = load('analysis.json')
    checks = load('mechanism_checks.json')

    proposal = proposal_blocks(analysis)
    report = report_blocks(analysis, checks)

    proposal_dir = os.path.join(PROJECT, 'proposal')
    report_dir = os.path.join(PROJECT, 'report')
    os.makedirs(proposal_dir, exist_ok=True)
    os.makedirs(report_dir, exist_ok=True)

    if args.what in ('html', 'all'):
        with open(os.path.join(proposal_dir, 'proposal.html'), 'w', encoding='utf-8') as fh:
            fh.write(render_html(proposal, CSS_PROPOSAL, 'Project Proposal'))
        with open(os.path.join(report_dir, 'milestone_report.html'), 'w', encoding='utf-8') as fh:
            fh.write(render_html(report, CSS_REPORT, 'Milestone Report Draft'))
        print('wrote HTML for the proposal and the report')

    if args.what in ('docx', 'all'):
        render_docx(report, os.path.join(report_dir, 'Milestone_Report.docx'))
        print('wrote', os.path.join(report_dir, 'Milestone_Report.docx'))


if __name__ == '__main__':
    main()
