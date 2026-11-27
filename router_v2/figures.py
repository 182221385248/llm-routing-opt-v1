"""Report figures for V2 in the MIT palette, built only from CSVs written by router_v2.run."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from .data import OUT

# MIT palette: MIT Red, a darker red, three grays, black.
MIT_RED, MIT_DARK, GRAY, LIGHT, PALE, BLACK = '#A31F34', '#750014', '#8A8B8C', '#C2C0BF', '#E6E5E4', '#000000'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10.5, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.edgecolor': '#444444', 'axes.titleweight': 'bold',
                     'axes.titlesize': 12, 'legend.frameon': False, 'savefig.dpi': 200})

STYLE = {  # method: colour, marker, linestyle
    'OPT': (MIT_RED, 'o', '-'), 'Greedy tree': (GRAY, 's', '--'),
    'Regress-and-compare': (BLACK, '^', ':'), 'Random mixture': (LIGHT, 'X', '-.'),
    'Label tree (CART)': (MIT_DARK, 'D', '')}


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches='tight')
    plt.close(fig)


def fig1_v1_decomposition():
    d = pd.read_csv(OUT / 'v1_saving_by_family.csv').sort_values('share_of_total_saving')
    fig, ax = plt.subplots(figsize=(8, 3.8))
    cols = [MIT_RED if f == 'GSM8K' else LIGHT for f in d.family]
    ax.barh(d.family, 100 * d.share_of_total_saving, color=cols)
    for y, (v, g) in enumerate(zip(d.share_of_total_saving, d.share_to_gpt4)):
        ax.text(100 * v + 1, y, f'{100 * v:.1f}%   (sent to GPT-4: {100 * g:.0f}%)', va='center', fontsize=9)
    ax.set_xlim(0, 135); ax.set_xlabel('Share of V1 test-set cost saving at λ = 0.1 (%)')
    ax.set_title('Figure 1. 93% of V1\'s 53% cost saving comes from GSM8K', loc='left')
    _save(fig, 'fig1_v1_saving_by_family.png')


def fig2_quality_cost(m):
    sub = m[(m.population == 'primary_binary') & (m.seed == 'v1')]
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    fixed = sub[(sub['lambda'] == 0) & sub.method.str.startswith('Always')]
    ax.scatter(fixed.cost_per_1000_usd, fixed.quality, s=80, color=BLACK, marker='s', zorder=6, label='Fixed models')
    for r in fixed.itertuples():
        ax.annotate(r.method.replace('Always ', 'Always '), (r.cost_per_1000_usd, r.quality),
                    xytext=(8, -4), textcoords='offset points', fontsize=9.5)
    for meth, (col, mk, ls) in STYLE.items():
        s = sub[sub.method == meth].sort_values('lambda')
        if meth == 'Label tree (CART)':
            ax.scatter(s.cost_per_1000_usd.iloc[0], s.quality.iloc[0], s=70, facecolor='none', edgecolor=col,
                       marker=mk, lw=1.6, zorder=7, label='Label tree (all λ: always Mixtral)')
            continue
        ax.plot(s.cost_per_1000_usd, s.quality, color=col, marker=mk, ls=ls, lw=2 if meth == 'OPT' else 1.5,
                ms=6, label=meth, zorder=5 if meth == 'OPT' else 3)
    opt = sub[sub.method == 'OPT'].sort_values('lambda')
    offsets = {0.0: (0, 12, 'center'), 0.05: (-14, -22, 'right'), 0.2: (-10, 8, 'right'),
               0.4: (-12, 10, 'right'), 0.8: (-10, -14, 'right')}
    for (c, q), g in opt.groupby(['cost_per_1000_usd', 'quality']):
        dx, dy, ha = offsets.get(float(g['lambda'].min()), (-8, 10, 'right'))
        ax.annotate('λ = ' + ', '.join(f'{v:g}' for v in g['lambda']), (c, q), xytext=(dx, dy),
                    textcoords='offset points', fontsize=8.5, color=MIT_RED, ha=ha)
    ax.set(xlabel='Historical inference cost (USD per 1,000 prompts)', ylabel='Mean recorded quality (accuracy)')
    ax.set_title('Figure 2. Quality–cost frontier on held-out test prompts (binary-score tasks)', loc='left')
    ax.grid(alpha=.25, color=LIGHT); ax.legend(loc='lower right', fontsize=9)
    _save(fig, 'fig2_quality_cost_primary.png')


def fig3_seeds(m):
    sub = m[m.population == 'primary_binary']
    rows = []
    for (seed, lam), g in sub.groupby(['seed', 'lambda']):
        r = g.set_index('method').reward
        rows.append({'lambda': lam, 'Best fixed model': r['OPT'] - r['Best fixed (train)'],
                     'Greedy tree': r['OPT'] - r['Greedy tree'], 'Regress-and-compare': r['OPT'] - r['Regress-and-compare']})
    d = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    lams = sorted(d['lambda'].unique()); x = np.arange(len(lams))
    for k, (name, col, mk) in enumerate([('Best fixed model', MIT_RED, 'o'), ('Greedy tree', GRAY, 's'),
                                         ('Regress-and-compare', BLACK, '^')]):
        agg = d.groupby('lambda')[name].agg(['mean', 'min', 'max']).loc[lams]
        xs = x + (k - 1) * 0.12
        ax.errorbar(xs, agg['mean'], yerr=[agg['mean'] - agg['min'], agg['max'] - agg['mean']], color=col,
                    marker=mk, capsize=3, lw=1.6, ls='-', label='OPT minus ' + name.lower())
    ax.axhline(0, color=BLACK, lw=.8)
    ax.set_xticks(x, [f'{v:g}' for v in lams]); ax.set_xlabel('Cost sensitivity λ')
    ax.set_ylabel('Test reward difference')
    ax.set_title('Figure 3. OPT gains over the best fixed model on all 5 splits (mean, min–max)', loc='left')
    ax.grid(alpha=.25, color=LIGHT, axis='y'); ax.legend(fontsize=9, loc='upper left')
    _save(fig, 'fig3_gain_across_splits.png')


def fig4_tree():
    op = pd.read_csv(OUT / 'operating_points.csv', dtype={'seed': str})
    row = op[(op.population == 'primary_binary') & (op.seed == 'v1')].iloc[0]; lam = row.chosen_lambda
    text = (OUT / 'learned_trees.txt').read_text().split('## ')
    block = [b for b in text if b.startswith(f'primary_binary | seed v1 | lambda {lam} ')][0]
    fig, ax = plt.subplots(figsize=(8.5, 4.3)); ax.axis('off'); ax.set_xlim(0, 1); ax.set_ylim(0, 1)

    def box(x, y, s, leaf=False, red=False):
        fc = MIT_RED if red else (PALE if leaf else 'white')
        ax.add_patch(FancyBboxPatch((x - .15, y - .075), .3, .15, boxstyle='round,pad=0.01',
                                    fc=fc, ec=MIT_RED if not leaf or red else GRAY, lw=1.5))
        ax.text(x, y, s, ha='center', va='center', fontsize=10, color='white' if red else BLACK)

    def edge(x1, y1, x2, y2, lab):
        ax.plot([x1, x2], [y1 - .075, y2 + .075], color=GRAY, lw=1.2)
        ax.text((x1 + x2) / 2 + (-.03 if x2 < x1 else .03), (y1 + y2) / 2, lab, ha='center', fontsize=9, color=GRAY)

    import re
    leaves = re.findall(r'-> (\S+) \(train n=([\d,]+)\)', block)
    thr = re.findall(r'if (\w+) <= ([\d.]+)', block)
    box(.30, .82, f'Prompt characters ≤ {float(thr[0][1]):,.0f}?')
    box(.17, .45, f'{leaves[0][0]}\ntrain n = {leaves[0][1]}', leaf=True)
    box(.55, .45, 'Multiple-choice format?')
    box(.38, .10, f'{leaves[1][0]}\ntrain n = {leaves[1][1]}', red=True)
    box(.75, .10, f'{leaves[2][0]}\ntrain n = {leaves[2][1]}', leaf=True)
    edge(.30, .82, .17, .45, 'yes'); edge(.30, .82, .55, .45, 'no')
    edge(.55, .45, .38, .10, 'no'); edge(.55, .45, .75, .10, 'yes')
    ax.text(.86, .62, f'Operating point λ = {lam:g}\n(chosen on validation)\n\nTest vs always GPT-4:\nquality {row.quality_change:+.4f}\ncost {-row.cost_saving_pct:.1f}%',
            fontsize=9.5, va='center', ha='center', color=BLACK)
    ax.set_title('Figure 4. Learned routing rule at the operating point (V1 split)', loc='left')
    _save(fig, 'fig4_operating_point_tree.png')


def fig5_lofo():
    df = pd.read_csv(OUT / 'leave_one_family_out.csv')
    s = df[df['lambda'] == 0.1]
    fams = sorted(s.held_out_family.unique())
    meths = [('OPT', MIT_RED), ('Best fixed (other families)', GRAY), ('Regress-and-compare', BLACK)]
    fig, ax = plt.subplots(figsize=(8.5, 4.2)); w = .26
    for k, (m, c) in enumerate(meths):
        v = [s[(s.held_out_family == f) & (s.method == m)].reward.iloc[0] for f in fams]
        ax.bar(np.arange(len(fams)) + (k - 1) * w, v, w, color=c, label=m)
    ax.set_xticks(np.arange(len(fams)), [f'{f}\nn = {s[s.held_out_family == f].n_eval.iloc[0]:,}' for f in fams], fontsize=9)
    ax.set_ylabel('Reward on the unseen family (λ = 0.1)')
    ax.set_title('Figure 5. Leave-one-family-out: the rule breaks on Winogrande', loc='left')
    ax.legend(fontsize=9, ncol=3, loc='upper center', bbox_to_anchor=(.5, -.2)); ax.grid(alpha=.25, color=LIGHT, axis='y')
    _save(fig, 'fig5_leave_one_family_out.png')


def fig6_ablation():
    df = pd.read_csv(OUT / 'feature_ablations.csv')
    g = df.groupby(['features', 'lambda']).gain_vs_best_fixed.mean().unstack()
    order = ['All four features', 'Length + MC', 'Without length', 'Without multiple-choice',
             'Format only (code + MC)', 'Length only', 'Digits only']
    g = g.loc[order][[0.05, 0.1, 0.2]]  # lambda = 0.4: every subset ties best fixed (gain 0)
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    shades = {0.05: LIGHT, 0.1: GRAY, 0.2: MIT_RED}
    w = .26
    for k, lam in enumerate(g.columns):
        ax.barh(np.arange(len(g)) + (k - 1) * w, g[lam], w, color=shades[lam], edgecolor=GRAY, lw=.4, label=f'λ = {lam:g}')
    ax.set_yticks(np.arange(len(g)), g.index); ax.invert_yaxis(); ax.axvline(0, color=BLACK, lw=.8)
    ax.set_xlabel('Test reward gain over best fixed model (mean of 5 splits)')
    ax.set_title('Figure 6. Length + multiple-choice format carry the whole gain', loc='left')
    ax.legend(fontsize=9, loc='lower right'); ax.grid(alpha=.25, color=LIGHT, axis='x')
    _save(fig, 'fig6_feature_ablations.png')


def make_all():
    m = pd.read_csv(OUT / 'test_metrics_all_seeds.csv', dtype={'seed': str})
    fig1_v1_decomposition(); fig2_quality_cost(m); fig3_seeds(m); fig4_tree(); fig5_lofo(); fig6_ablation()


if __name__ == '__main__':
    make_all()
