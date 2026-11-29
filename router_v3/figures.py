"""V3 report figures in the MIT palette, built from results/router_v3 CSVs."""
import json
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from .data import OUT

MIT_RED, MIT_DARK, GRAY, LIGHT, PALE, BLACK = '#A31F34', '#750014', '#8A8B8C', '#C2C0BF', '#E6E5E4', '#000000'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10.5, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.edgecolor': '#444444', 'axes.titleweight': 'bold',
                     'axes.titlesize': 12, 'legend.frameon': False, 'savefig.dpi': 200})
OPT = 'OPT (features + embeddings)'
STYLE = {OPT: (MIT_RED, 'o', '-', 2.2), 'OPT (prompt features only)': (MIT_DARK, 's', '--', 1.5),
         'Regress-and-compare (HAIM-style)': (BLACK, '^', ':', 1.5), 'RouteLLM-style classifier': (GRAY, 'D', '-', 1.5),
         'FrugalGPT-style cascade': (LIGHT, 'P', '-.', 1.8)}


def _save(fig, name):
    fig.tight_layout(); fig.savefig(OUT / name, bbox_inches='tight'); plt.close(fig)


def _m():
    return pd.read_csv(OUT / 'test_metrics_all_seeds.csv', dtype={'seed': str})


def fig_frontier(m):
    sub = m[m.seed == 'v1']
    fig, ax = plt.subplots(figsize=(8.8, 5.6))
    fixed = sub[(sub['lambda'] == 0) & sub.method.str.startswith('Always ')]
    ax.scatter(fixed.cost_per_1000_usd, fixed.quality, s=70, color=BLACK, marker='s', zorder=6, label='Fixed models (Pareto set)')
    for r in fixed.itertuples():
        ax.annotate(r.method.replace('Always ', ''), (r.cost_per_1000_usd, r.quality), xytext=(7, -12),
                    textcoords='offset points', fontsize=9)
    for meth, (col, mk, ls, lw) in STYLE.items():
        s = sub[sub.method == meth].sort_values('lambda')
        ax.plot(s.cost_per_1000_usd, s.quality, color=col, marker=mk, ls=ls, lw=lw, ms=6, label=meth, zorder=5 if meth == OPT else 3)
    b = sub[sub.method == 'Cascade with oracle verifier (bound)'].sort_values('lambda')
    ax.scatter(b.cost_per_1000_usd, b.quality, facecolor='none', edgecolor=GRAY, marker='o', s=40, label='Cascade, perfect verifier (idealized reference)')
    ax.set_xscale('log')
    ax.set(xlabel='Historical cost incl. router (USD per 1,000 prompts, log scale)', ylabel='Mean recorded accuracy')
    ax.set_title('Quality–cost frontier: interpretable vs practical routers (test)', loc='left')
    ax.grid(alpha=.25, color=LIGHT, which='both'); ax.legend(loc='lower right', fontsize=8.5)
    _save(fig, 'v3_fig_frontier.png')


def fig_compare():
    b = pd.read_csv(OUT / 'paired_bootstrap_v1split.csv')
    comps = ['Best fixed model (train)', 'OPT (prompt features only)', 'Greedy tree (features + embeddings)',
             'Regress-and-compare (HAIM-style)', 'RouteLLM-style classifier', 'FrugalGPT-style cascade']
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, lam in zip(axes, [0.1, 0.2]):
        s = b[b['lambda'] == lam].set_index('comparison')
        vals = [s.loc[f'{OPT} minus {c}'] for c in comps]
        y = np.arange(len(comps))
        mean = np.array([v.mean_difference for v in vals])
        ax.barh(y, mean, color=[MIT_RED if x > 0 else GRAY for x in mean], height=.6)
        ax.errorbar(mean, y, xerr=[mean - np.array([v.ci95_low for v in vals]), np.array([v.ci95_high for v in vals]) - mean],
                    fmt='none', ecolor=BLACK, capsize=3, lw=1)
        ax.axvline(0, color=BLACK, lw=.8); ax.set_title(f'λ = {lam:g}', loc='left')
        ax.set_yticks(y, comps); ax.invert_yaxis(); ax.grid(alpha=.25, color=LIGHT, axis='x')
        ax.set_xlabel('OPT reward minus comparator (95% CI)')
    fig.suptitle('Embedding OPT against each comparator, router cost included', x=0.02, ha='left', fontweight='bold')
    _save(fig, 'v3_fig_compare.png')


def fig_imputation():
    d = pd.read_csv(OUT / 'imputation_routing.csv')
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=False)
    style = {'Mean imputation': (GRAY, 's', '--'), 'opt.knn (Lecture 20)': (MIT_RED, 'o', '-'),
             'SVD imputation': (BLACK, '^', ':'), 'Complete cases only': (LIGHT, 'X', '-.')}
    for ax, lam in zip(axes, [0.1, 0.2]):
        s = d[d['lambda'] == lam]
        ref = s[s.method == 'Fully observed (reference)'].test_reward.mean()
        ax.axhline(ref, color=MIT_DARK, lw=1, ls='--'); ax.text(50, ref, 'all evaluations observed', va='bottom', ha='center', fontsize=8.5, color=MIT_DARK)
        for meth, (c, mk, ls) in style.items():
            t = s[s.method == meth].sort_values('missing_rate')
            ax.plot(100 * t.missing_rate, t.test_reward, color=c, marker=mk, ls=ls, label=meth)
        ax.set_xlabel('Share of training evaluations hidden (%)'); ax.set_ylabel('Test reward'); ax.set_title(f'λ = {lam:g}', loc='left')
        ax.grid(alpha=.25, color=LIGHT)
    axes[0].legend(fontsize=8.5)
    fig.suptitle('Training the router with missing evaluations: imputation vs complete cases', x=0.02, ha='left', fontweight='bold')
    _save(fig, 'v3_fig_imputation.png')


def _draw_tree(ax, node, x, y, dx, names, models):
    if 'model' in node:
        ax.add_patch(FancyBboxPatch((x - .11, y - .06), .22, .12, boxstyle='round,pad=0.01', fc=PALE, ec=GRAY, lw=1.4))
        ax.text(x, y, models[node['model']], ha='center', va='center', fontsize=9.5)
        return
    ax.add_patch(FancyBboxPatch((x - .14, y - .06), .28, .12, boxstyle='round,pad=0.01', fc='white', ec=MIT_RED, lw=1.5))
    nm = names[node['feature']]
    label = f"Not {nm.lower()}?" if nm.endswith('format') and node['threshold'] == 0.5 else f"{nm}\n≤ {node['threshold']:,.4g}?"
    ax.text(x, y, label, ha='center', va='center', fontsize=9.5)
    for child, nx, lab in [(node['left'], x - dx, 'yes'), (node['right'], x + dx, 'no')]:
        ny = y - .38
        ax.plot([x, nx], [y - .06, ny + .06], color=GRAY, lw=1.1)
        ax.text((x + nx) / 2, (y + ny) / 2, lab, fontsize=8.5, color=GRAY, ha='center')
        _draw_tree(ax, child, nx, ny, dx / 2, names, models)


def fig_tree():
    p = OUT / 'readable_tree.json'
    if not p.exists():
        return
    t = json.loads(p.read_text())
    fig, ax = plt.subplots(figsize=(9, 4.4)); ax.axis('off'); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    labels = {'prompt_characters': 'Prompt characters', 'multiple_choice_indicator': 'Multiple-choice format',
              'digit_proportion': 'Digit share', 'code_indicator': 'Code format'}
    _draw_tree(ax, t['tree'], .5, .86, .25, [labels.get(n, n) for n in t['feature_names']], t['models'])
    ax.set_title(f"Prompt-feature policy tree over 5 models, λ = {t['lambda']:g} (V1 split)", loc='left')
    _save(fig, 'v3_fig_tree.png')


def fig_lofo():
    d = pd.read_csv(OUT / 'leave_one_family_out.csv')
    s = d[d['lambda'] == 0.1]
    fams = sorted(s.held_out_family.unique())
    meths = [(OPT, MIT_RED), ('Best fixed model (train)', GRAY), ('Regress-and-compare (HAIM-style)', BLACK),
             ('RouteLLM-style classifier', LIGHT)]
    fig, ax = plt.subplots(figsize=(9, 4.2)); w = .2
    for k, (mm, c) in enumerate(meths):
        v = [s[(s.held_out_family == f) & (s.method == mm)].reward.iloc[0] for f in fams]
        ax.bar(np.arange(len(fams)) + (k - 1.5) * w, v, w, color=c, label=mm)
    ax.set_xticks(np.arange(len(fams)), [f'{f}\nn = {s[s.held_out_family == f].n_eval.iloc[0]:,}' for f in fams], fontsize=9)
    ax.set_ylabel('Reward on the unseen family (λ = 0.1)')
    ax.set_title('Leave-one-benchmark-family-out transfer', loc='left')
    ax.legend(fontsize=8.5, ncol=2, loc='upper center', bbox_to_anchor=(.5, -.2)); ax.grid(alpha=.25, color=LIGHT, axis='y')
    _save(fig, 'v3_fig_lofo.png')


def make_all():
    m = _m()
    fig_frontier(m); fig_compare(); fig_imputation(); fig_tree(); fig_lofo()


if __name__ == '__main__':
    make_all()
