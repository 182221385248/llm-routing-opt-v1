"""Refinements from the book (Homework 6): structured missingness and low-rank completion with side information.

    python -m router_v3.refine            # writes results/router_v3/refine_*.csv and the figure

Change 1 (Chapter 19, optimal imputation). Section 5.1 of the report hides training scores completely at random,
with one mask per rate and a fixed 2.5% leaf size. Here missingness follows two patterns that arise in practice:
  * 'GPT-4 sampled'  : GPT-4 is evaluated on a random 20% of prompts (it is the most expensive model);
  * 'Yi-34B added late': Yi-34B is evaluated on the prompts of a random half of the tasks only.
Masks are drawn on training and validation prompts together, each pattern is repeated over five masks on each of
the five splits, the minimum leaf size is chosen on the (imputed) validation rewards, and the policy is evaluated
on the observed test outcomes.

Change 2 (Chapter 24, matrix completion with side information). The prompt-by-model score matrix is completed as
    s_ij ~ mu_j + (x_i' B + u_i)' v_j,
where x_i are prompt features (four surface features and 16 embedding components), B maps features to the
r-dimensional prompt factor, u_i is a ridge-penalised prompt-specific correction and v_j is the model factor.
The problem is solved by alternating ridge regressions; the rank r in {1, 2, 3, 4} is chosen on a held-out tenth
of the observed cells. It is compared with column means, opt.knn and the rank-four SVD of the report, under the
two structured patterns above and the completely random masks of Section 5.1.
"""
import time
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from .data import load, subset, splits_for, pareto_models, OUT
from .tree import Prepared, fit, predict
from .routers import embed_cost
from .impute import mask_mcar, mean_impute, opt_knn, svd_impute, impute_cost

SEEDS = ['v1', 1, 2, 3, 4]
MASK_REPS = 3
LAMS = [0.1, 0.2]
LEAF_FRACS = [0.01, 0.025, 0.05, 0.10]
RANKS = [1, 2, 3, 4]
MCAR_RATES = [0.25, 0.5, 0.75]


class Light:
    """Training, validation and test parts with the features used by the embedding-enabled OPT."""

    def __init__(self, d, seed):
        s = splits_for(d, seed)
        self.tr, self.va, self.te = (subset(d, s == k) for k in ['train', 'validation', 'test'])
        models = list(d['models'])
        self.A = pareto_models(self.tr['q'], self.tr['c'])
        self.names = [models[m] for m in self.A]
        self.ref = self.tr['c'][:, models.index('GPT-4')].mean()
        pca = PCA(n_components=16, random_state=0).fit(self.tr['emb'])
        for p in (self.tr, self.va, self.te):
            pcs = pca.transform(p['emb'])
            p['Ft'] = np.hstack([p['x4'], pcs[:, :5]])
            p['side'] = pcs
            p['qa'], p['ca'] = p['q'][:, self.A], p['c'][:, self.A]
            p['emb_cost'] = embed_cost(p['prompt_tokens'])
        self.prep = Prepared(self.tr['Ft'])


# ---------------------------------------------------------------- masks (True = observed)
def mask_column_sample(n, k, col, frac, rng):
    obs = np.ones((n, k), dtype=bool)
    obs[:, col] = rng.random(n) < frac
    return obs


def mask_task_block(tasks, k, col, frac, rng):
    obs = np.ones((len(tasks), k), dtype=bool)
    ut = np.unique(tasks)
    seen = rng.choice(ut, size=int(round(frac * len(ut))), replace=False)
    obs[:, col] = np.isin(tasks, seen)
    return obs


# ---------------------------------------------------------------- Chapter 24: completion with side information
def _standardise(x):
    return (x - x.mean(0)) / (x.std(0) + 1e-9)


def imc(S, obs, X, rank, iters=40, lam_v=1.0, lam_b=1.0, lam_u=10.0, tol=1e-5, seed=0):
    """Low-rank completion with side information: s_ij ~ mu_j + (x_i'B + u_i)'v_j, alternating ridge regressions."""
    n, k = S.shape
    X = np.hstack([_standardise(X), np.ones((n, 1))])
    d = X.shape[1]
    rng = np.random.default_rng(seed)
    W = mean_impute(S, obs)
    U0, s0, Vt0 = np.linalg.svd(W - W.mean(0), full_matrices=False)
    V = (Vt0[:rank].T * np.sqrt(s0[:rank] / np.sqrt(n))) + 1e-3 * rng.standard_normal((k, rank))
    B = np.zeros((d, rank)); Uc = np.zeros((n, rank))
    mu = W.mean(0)
    ii, jj = np.nonzero(obs); y = S[ii, jj]
    patterns = {}
    for idx, row in enumerate(map(bytes, np.packbits(obs, axis=1))):
        patterns.setdefault(row, []).append(idx)
    patterns = [(np.array(v), obs[v[0]]) for v in patterns.values()]
    prev = None
    for _ in range(iters):
        # feature map B: y - mu_j - u_i'v_j = x_i' B v_j  -> linear in vec(B)
        r = y - mu[jj] - np.einsum('nr,nr->n', Uc[ii], V[jj])
        Z = (X[ii][:, :, None] * V[jj][:, None, :]).reshape(len(ii), d * rank)
        B = np.linalg.solve(Z.T @ Z + lam_b * np.eye(d * rank), Z.T @ r).reshape(d, rank)
        # prompt corrections, grouped by observation pattern
        XB = X @ B
        for rows, o in patterns:
            Vo = V[o]
            G = Vo.T @ Vo + lam_u * np.eye(rank)
            R = S[np.ix_(rows, np.flatnonzero(o))] - mu[o] - XB[rows] @ Vo.T
            Uc[rows] = np.linalg.solve(G, Vo.T @ R.T).T
        P = X @ B + Uc
        # model factors and intercepts
        for j in range(k):
            o = obs[:, j]
            A = np.hstack([np.ones((o.sum(), 1)), P[o]])
            reg = lam_v * np.eye(rank + 1); reg[0, 0] = 0
            sol = np.linalg.solve(A.T @ A + reg, A.T @ S[o, j])
            mu[j], V[j] = sol[0], sol[1:]
        L = mu + (X @ B + Uc) @ V.T
        loss = ((L[ii, jj] - y) ** 2).mean()
        if prev is not None and abs(prev - loss) < tol:
            break
        prev = loss
    return np.clip(np.where(obs, S, L), 0, 1)


def imc_select(S, obs, X, ranks=RANKS, holdout=0.1, seed=0):
    """Choose the rank on a held-out share of the observed cells, then refit on all observed cells."""
    rng = np.random.default_rng(seed)
    ho = obs & (rng.random(obs.shape) < holdout)
    ho[ho.sum(1) == obs.sum(1)] = False                  # keep at least one observed cell per row
    fit_obs = obs & ~ho
    errs = {r: np.abs(imc(S, fit_obs, X, r)[ho] - S[ho]).mean() for r in ranks}
    r = min(errs, key=errs.get)
    return imc(S, obs, X, r), r, errs


# ---------------------------------------------------------------- one experiment
def reward(q, c, lam, ref):
    return q - lam * c / ref


def run_one(L, obs_all, pattern, rep, rows, errs):
    tr, va, te = L.tr, L.va, L.te
    ntr = len(tr['qa'])
    Q = np.vstack([tr['qa'], va['qa']]); C = np.vstack([tr['ca'], va['ca']])
    side = np.vstack([tr['side'], va['side']])
    X = np.hstack([np.vstack([tr['x4'], va['x4']]).astype(float), side])
    tokens = np.concatenate([tr['prompt_tokens'], va['prompt_tokens']])
    hidden = ~obs_all
    Cimp = impute_cost(C, obs_all, tokens)
    t0 = time.perf_counter()
    W_imc, rank, rank_err = imc_select(Q, obs_all, X, seed=rep)
    t_imc = time.perf_counter() - t0
    imps = {'Column means': mean_impute(Q, obs_all),
            'opt.knn': opt_knn(Q, obs_all, side)[0],
            'Rank-four SVD (report)': svd_impute(Q, obs_all, side),
            'Low-rank with side information': W_imc}
    for name, W in imps.items():
        rec = {}
        for lam in LAMS:
            Rt, Rw = reward(Q, C, lam, L.ref), reward(W, Cimp, lam, L.ref)
            aff = hidden.any(1)
            rec[lam] = float((Rw[aff].argmax(1) == Rt[aff].argmax(1)).mean())
        errs.append({'seed': str(L.seed), 'pattern': pattern, 'mask': rep, 'method': name,
                     'hidden_share': float(hidden.mean()), 'mae_hidden': float(np.abs(W[hidden] - Q[hidden]).mean()),
                     'best_action_recovery_l0.1': rec[0.1], 'best_action_recovery_l0.2': rec[0.2],
                     'chosen_rank': rank if name.startswith('Low-rank') else np.nan,
                     'seconds': t_imc if name.startswith('Low-rank') else np.nan})
    cc = obs_all[:ntr].all(1)
    for lam in LAMS:
        Rte = reward(te['qa'], te['ca'], lam, L.ref)
        emb = lam * te['emb_cost'].mean() / L.ref
        mls = sorted({max(1, int(np.ceil(f * ntr))) for f in LEAF_FRACS})
        Rtrue = reward(Q, C, lam, L.ref)
        variants = {'Fully observed (reference)': (L.prep, Rtrue[:ntr], Rtrue[ntr:])}
        for name, W in imps.items():
            Rw = reward(W, Cimp, lam, L.ref)
            variants[name] = (L.prep, Rw[:ntr], Rw[ntr:])
        for name, (prep, Rtr, Rva) in variants.items():
            trees = fit(prep, Rtr, mls)
            best = max(mls, key=lambda m: (Rva[np.arange(len(Rva)), predict(trees[m], va['Ft'])].mean(), m))
            a = predict(trees[best], te['Ft']); i = np.arange(len(a))
            rows.append({'seed': str(L.seed), 'pattern': pattern, 'mask': rep, 'lambda': lam, 'method': name,
                         'min_leaf': best, 'test_quality': te['qa'][i, a].mean(),
                         'test_cost_per_1000_usd': 1000 * (te['ca'][i, a] + te['emb_cost']).mean(),
                         'test_reward': Rte[i, a].mean() - emb})
        # complete cases: training rows with every model observed; validation rows likewise
        ccv = obs_all[ntr:].all(1)
        ml_cc = [m for m in sorted({max(1, int(np.ceil(f * cc.sum()))) for f in LEAF_FRACS})]
        if cc.sum() >= 200 and ccv.sum() >= 50:
            Rtr_cc = Rtrue[:ntr][cc]; Rva_cc = Rtrue[ntr:][ccv]
            trees = fit(Prepared(tr['Ft'][cc]), Rtr_cc, ml_cc)
            best = max(ml_cc, key=lambda m: (Rva_cc[np.arange(len(Rva_cc)), predict(trees[m], va['Ft'][ccv])].mean(), m))
            a = predict(trees[best], te['Ft']); i = np.arange(len(a))
            rows.append({'seed': str(L.seed), 'pattern': pattern, 'mask': rep, 'lambda': lam, 'method': 'Complete cases only',
                         'min_leaf': best, 'test_quality': te['qa'][i, a].mean(),
                         'test_cost_per_1000_usd': 1000 * (te['ca'][i, a] + te['emb_cost']).mean(),
                         'test_reward': Rte[i, a].mean() - emb, 'complete_rows': int(cc.sum())})


def main(seeds=SEEDS, reps=MASK_REPS, tag=''):
    t0 = time.perf_counter()
    d_all = load()
    d = subset(d_all, d_all['binary'] & d_all['complete'])
    rows, errs = [], []
    for seed in seeds:
        L = Light(d, seed); L.seed = seed
        n = len(L.tr['qa']) + len(L.va['qa']); k = len(L.A)
        tasks = np.concatenate([L.tr['task'], L.va['task']])
        g4, yi = L.names.index('GPT-4'), L.names.index('Yi-34B')
        for rep in range(reps):
            ck = OUT / 'refine_ckpt' / f'{seed}_{rep}'
            if (ck.parent / (ck.name + '_r.csv')).exists():          # resume after an interruption
                rows += pd.read_csv(ck.parent / (ck.name + '_r.csv')).to_dict('records')
                errs += pd.read_csv(ck.parent / (ck.name + '_e.csv')).to_dict('records')
                continue
            n_r, n_e = len(rows), len(errs)
            rng = np.random.default_rng(10_000 * (0 if seed == 'v1' else seed) + rep)
            masks = {'GPT-4 sampled (20%)': mask_column_sample(n, k, g4, 0.2, rng),
                     'Yi-34B added late (half of tasks)': mask_task_block(tasks, k, yi, 0.5, rng)}
            for rate in MCAR_RATES:
                masks[f'Random {int(rate * 100)}%'] = mask_mcar((n, k), rate, seed=int(rng.integers(1 << 30)))
            for pattern, obs in masks.items():
                run_one(L, obs, pattern, rep, rows, errs)
            ck.parent.mkdir(exist_ok=True)
            pd.DataFrame(rows[n_r:]).to_csv(ck.parent / (ck.name + '_r.csv'), index=False)
            pd.DataFrame(errs[n_e:]).to_csv(ck.parent / (ck.name + '_e.csv'), index=False)
            print(f'seed {seed} mask {rep} done ({time.perf_counter() - t0:.0f}s)', flush=True)
    r, e = pd.DataFrame(rows), pd.DataFrame(errs)
    r.to_csv(OUT / f'refine_routing{tag}.csv', index=False); e.to_csv(OUT / f'refine_imputation{tag}.csv', index=False)
    if not tag:
        summarise(r, e)
    print('done in', round(time.perf_counter() - t0), 's')


def summarise(r=None, e=None):
    r = pd.read_csv(OUT / 'refine_routing.csv') if r is None else r
    e = pd.read_csv(OUT / 'refine_imputation.csv') if e is None else e
    s = (r.groupby(['pattern', 'lambda', 'method'])
          .agg(reward_mean=('test_reward', 'mean'), reward_sd=('test_reward', 'std'),
               quality=('test_quality', 'mean'), cost=('test_cost_per_1000_usd', 'mean'), runs=('test_reward', 'size'))
          .reset_index())
    ref = s[s.method == 'Fully observed (reference)'].set_index(['pattern', 'lambda']).reward_mean
    s['gap_to_full'] = s.reward_mean - [ref[(p, l)] for p, l in zip(s.pattern, s['lambda'])]
    s.to_csv(OUT / 'refine_routing_summary.csv', index=False)
    # paired gaps (same split, mask, lambda) for the main comparisons
    key = ['seed', 'pattern', 'mask', 'lambda']
    piv = r.pivot_table(index=key, columns='method', values='test_reward')
    pairs = []
    for a, b in [('opt.knn', 'Column means'), ('Low-rank with side information', 'Rank-four SVD (report)'),
                 ('Low-rank with side information', 'opt.knn'), ('opt.knn', 'Complete cases only')]:
        if a in piv and b in piv:
            dd = (piv[a] - piv[b]).dropna().groupby(level=['pattern', 'lambda'])
            pairs.append(dd.agg(['mean', 'std', 'count', lambda x: (x > 0).mean()])
                         .rename(columns={'<lambda_0>': 'share_positive'}).assign(comparison=f'{a} minus {b}').reset_index())
    pd.concat(pairs).to_csv(OUT / 'refine_paired.csv', index=False)
    es = e.groupby(['pattern', 'method']).agg(mae=('mae_hidden', 'mean'), recovery_l01=('best_action_recovery_l0.1', 'mean'),
                                              recovery_l02=('best_action_recovery_l0.2', 'mean'),
                                              rank_mode=('chosen_rank', lambda x: x.mode().iloc[0] if x.notna().any() else np.nan)).reset_index()
    es.to_csv(OUT / 'refine_imputation_summary.csv', index=False)
    return s, es


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'quick':
        main(seeds=['v1'], reps=1)
    elif len(sys.argv) > 1 and sys.argv[1] == 'part':          # e.g. part v1,2,4  -> one process per core
        seeds = [x if x == 'v1' else int(x) for x in sys.argv[2].split(',')]
        main(seeds=seeds, tag='_part_' + sys.argv[2].replace(',', '-'))
    elif len(sys.argv) > 1 and sys.argv[1] == 'merge':
        parts = sorted(OUT.glob('refine_routing_part_*.csv'))
        r = pd.concat([pd.read_csv(p) for p in parts]); e = pd.concat([pd.read_csv(p.with_name(p.name.replace('routing', 'imputation'))) for p in parts])
        r.to_csv(OUT / 'refine_routing.csv', index=False); e.to_csv(OUT / 'refine_imputation.csv', index=False)
        summarise(r, e)
    else:
        main()


def figure(path=None):
    """Reward gap to the fully observed tree, by missingness pattern and imputation method (mean +/- s.d. over runs)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from pathlib import Path
    r = pd.read_csv(OUT / 'refine_routing.csv')
    full = r[r.method == 'Fully observed (reference)'].set_index(['seed', 'pattern', 'mask', 'lambda']).test_reward
    r = r[r.method != 'Fully observed (reference)'].copy()
    r['gap'] = r.test_reward.values - full.reindex(pd.MultiIndex.from_frame(r[['seed', 'pattern', 'mask', 'lambda']])).values
    pats = ['GPT-4 sampled (20%)', 'Yi-34B added late (half of tasks)', 'Random 25%', 'Random 50%', 'Random 75%']
    labels = ['GPT-4 on\n20% of prompts', 'Yi-34B on\nhalf of tasks', 'Random\n25%', 'Random\n50%', 'Random\n75%']
    meths = [('Complete cases only', '#8A8B8C', 'o'), ('Column means', '#C2C0BF', 's'), ('opt.knn', '#A31F34', 'D'),
             ('Rank-four SVD (report)', '#000000', '^'), ('Low-rank with side information', '#750014', 'v')]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3), sharey=True)
    for ax, lam in zip(axes, LAMS):
        for k, (m, col, mk) in enumerate(meths):
            sub = r[(r.method == m) & (r['lambda'] == lam)].groupby('pattern').gap.agg(['mean', 'std'])
            xs = [i + (k - 2) * 0.14 for i, p in enumerate(pats) if p in sub.index]
            ys = [sub.loc[p, 'mean'] for p in pats if p in sub.index]
            es = [sub.loc[p, 'std'] for p in pats if p in sub.index]
            ax.errorbar(xs, ys, yerr=es, fmt=mk, color=col, ms=5, capsize=2, lw=1,
                        label=m.replace(' (report)', ' (Section 5.1)'))
        ax.axhline(0, color='#A31F34', ls='--', lw=0.8)
        ax.set_xticks(range(len(pats))); ax.set_xticklabels(labels, fontsize=8)
        ax.set_title(f'λ = {lam}', fontsize=10, fontweight='bold', loc='left')
        ax.grid(axis='y', alpha=0.3)
    axes[0].set_ylabel('Test reward minus\nfully observed tree')
    axes[1].legend(fontsize=7, loc='lower left', frameon=False)
    fig.tight_layout()
    path = Path(path) if path else Path(__file__).resolve().parents[1] / 'report/figures/v3_refine.pdf'
    fig.savefig(path, bbox_inches='tight'); plt.close(fig)
    return path
