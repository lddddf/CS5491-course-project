"""Figures for the CB-NSC milestone report.

Writes 200 dpi PNGs to project/figures/.
Run: python project/code/make_figures.py
"""
from __future__ import annotations

import json
import math
import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, '..'))
RESULTS = os.path.join(PROJECT, 'results')
FIGURES = os.path.join(PROJECT, 'figures')
STARTER = os.path.abspath(os.path.join(PROJECT, '..', 'nsc-starter'))
sys.path.insert(0, STARTER)
sys.path.insert(0, HERE)

plt.rcParams.update({
    'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9,
    'axes.spines.top': False, 'axes.spines.right': False,
    'figure.dpi': 200, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
    'legend.frameon': False, 'font.family': 'DejaVu Sans',
})
BLUE, ORANGE, GREY = '#1f4e79', '#c55a11', '#7f7f7f'


def load(name):
    """Load the analysis and mechanism-check JSON."""
    with open(os.path.join(RESULTS, name)) as fh:
        return json.load(fh)


def fig_mechanism():
    """Figure 1: closed form vs Monte Carlo and the wiring counterfactual."""
    checks = load('mechanism_checks.json')
    rows = checks['mc_agreement']
    mc = [r['mc_mean'] for r in rows]
    form = [r['closed_form'] for r in rows]
    add = [r['additive'] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6))

    ax = axes[0]
    ax.loglog(mc, form, 'o', ms=4, color=BLUE, label='composed closed form')
    ax.loglog(mc, add, 's', ms=4, color=ORANGE, label='NSC additive term')
    lo, hi = min(mc + add) * 0.5, max(mc + add) * 2
    ax.plot([lo, hi], [lo, hi], '-', lw=0.8, color=GREY, label='y = x')
    ax.set_xlabel('exact Monte-Carlo branch capacity')
    ax.set_ylabel('closed-form capacity')
    ax.set_title('(a) branch capacity: exact vs closed form')
    ax.legend(loc='upper left', fontsize=7)

    ax = axes[1]
    rows2 = checks['graph_reparameterisation']['rows']
    x = range(len(rows2))
    ax.bar([i - 0.18 for i in x], [r['nsc_ratio_parallel_over_wide'] for r in rows2],
           width=0.34, color=ORANGE, label='NSC')
    ax.bar([i + 0.18 for i in x], [r['cb_ratio_parallel_over_wide'] for r in rows2],
           width=0.34, color=BLUE, label='CB-NSC')
    ax.axhline(1.0, color=GREY, lw=0.8, ls='--')
    ax.set_xticks(list(x))
    ax.set_xticklabels([f'{r["sigma"]:.2f}' for r in rows2])
    ax.set_xlabel('initialisation scale s')
    ax.set_ylabel('score ratio, parallel / wide')
    ax.set_title('(b) same linear map, two graph wirings')
    ax.legend(loc='upper left', fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, 'fig1_mechanism.png'))
    plt.close(fig)


def fig_ranking():
    """Figure 2: average ranks under both scores."""
    import json as _json
    analysis = load('analysis.json')['development']
    tr = analysis['pair_transitions']
    configs = _json.load(open(os.path.join(STARTER, 'data', 'architectures.json')))
    splits = _json.load(open(os.path.join(STARTER, 'data', 'splits.json')))
    labels = _json.load(open(os.path.join(STARTER, 'data', 'development_labels.json')))
    import cb_nsc
    sys.path.insert(0, HERE)
    from evaluate import ranks
    keys = splits['development']
    ppl = [labels[k]['valid_ppl'] for k in keys]
    s_nsc = [cb_nsc.ablation(configs[k]) for k in keys]
    s_cb = [cb_nsc.score(configs[k]) for k in keys]
    r_nsc, r_cb = ranks(s_nsc), ranks(s_cb)

    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6))
    ax = axes[0]
    categories = ['both', 'CB only', 'NSC only', 'neither']
    values = [tr['both'], tr['cb_only'], tr['nsc_only'], tr['neither']]
    colours = [GREY, BLUE, ORANGE, '#d9d9d9']
    bars = ax.bar(categories, values, color=colours)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, str(v), ha='center', fontsize=8)
    ax.set_ylabel('size-controlled pairs')
    ax.set_title('(a) pair ordering, 180 matched pairs')
    ax.set_ylim(0, max(values) * 1.18)

    ax = axes[1]
    sc = ax.scatter(r_nsc, r_cb, c=ppl, cmap='viridis_r', s=16, linewidths=0)
    ax.plot([0, 101], [0, 101], '-', lw=0.8, color=GREY)
    ax.set_xlim(0, 101)
    ax.set_ylim(0, 101)
    ax.set_xlabel('average rank, NSC')
    ax.set_ylabel('average rank, CB-NSC')
    ax.set_title('(b) rank displacement (colour: PPL)')
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
    cb.set_label('dev PPL', fontsize=7)
    cb.ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, 'fig2_ranking.png'))
    plt.close(fig)


def fig_selection():
    """Optional selection figure."""
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6), sharey=True)
    for ax, split, title in zip(axes, ('development', 'final'),
                                ('(a) development', '(b) final')):
        res = load(f'{split}_results.json')
        rows = res['selection']
        caps = sorted({s['parameter_cap'] // 1_000_000 for s in rows})
        series = [('NSC, k=1', 'original_nsc', 1, ORANGE),
                  ('CB-NSC, k=1', 'student', 1, BLUE),
                  ('NSC, k=3', 'original_nsc', 3, '#e2a87a'),
                  ('CB-NSC, k=3', 'student', 3, '#8fb3d1')]
        x = range(len(caps))
        for offset, (label, method, k, colour) in zip((-0.27, -0.09, 0.09, 0.27), series):
            values = [next(s for s in rows if s['parameter_cap'] // 1_000_000 == c
                           and s['k'] == k)['methods'][method]['mean_regret'] for c in caps]
            ax.bar([i + offset for i in x], values, width=0.16, color=colour, label=label)
        ax.set_xticks(list(x))
        ax.set_xticklabels([f'{c}M' for c in caps])
        ax.set_xlabel('parameter cap')
        ax.set_title(title)
        ax.set_ylim(0, 3.5)
    axes[0].set_ylabel('mean regret (PPL)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, fontsize=7,
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(os.path.join(FIGURES, 'fig3_selection.png'))
    plt.close(fig)


def fig_rank_only():
    """Single-panel rank displacement, used by the 4-page report."""
    import json as _json
    configs = _json.load(open(os.path.join(STARTER, 'data', 'architectures.json')))
    splits = _json.load(open(os.path.join(STARTER, 'data', 'splits.json')))
    labels = _json.load(open(os.path.join(STARTER, 'data', 'development_labels.json')))
    sys.path.insert(0, HERE)
    from evaluate import ranks
    import cb_nsc
    keys = splits['development']
    ppl = [labels[k]['valid_ppl'] for k in keys]
    r_nsc = ranks([cb_nsc.ablation(configs[k]) for k in keys])
    r_cb = ranks([cb_nsc.score(configs[k]) for k in keys])
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    sc = ax.scatter(r_nsc, r_cb, c=ppl, cmap='viridis_r', s=16, linewidths=0)
    ax.plot([0, 101], [0, 101], '-', lw=0.8, color=GREY)
    ax.set_xlim(0, 101)
    ax.set_ylim(0, 101)
    ax.set_xlabel('average rank, NSC')
    ax.set_ylabel('average rank, CB-NSC')
    cb = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label('dev PPL', fontsize=7)
    cb.ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, 'fig2_rank.png'))
    plt.close(fig)


def main():
    """Build the report figures."""
    os.makedirs(FIGURES, exist_ok=True)
    fig_mechanism()
    fig_ranking()
    fig_selection()
    fig_rank_only()
    print('wrote figures to', FIGURES)


if __name__ == '__main__':
    main()
