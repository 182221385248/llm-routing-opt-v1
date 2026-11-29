"""RouterBench V3 — responds to the instructor's feedback on top of V1 (benchmark) and V2.

    python -m router_v3.run          # needs data/routerbench/routerbench_v3_export.npz

New relative to V2:
  1. All 11 models; the action set is the training-set cost/quality Pareto frontier.
  2. Pretrained prompt embeddings (all-MiniLM-L6-v2), PCA-reduced on training data: 5 components
     enter the tree, 32 enter the HAIM-style regress-and-compare model.
  3. Policy-tree search over all thresholds at the second level (fine 1% grid at the root).
  4. Practical routers with their own cost counted: RouteLLM-style classifier, FrugalGPT-style cascade.
  5. Lecture-20 imputation: routers trained when a share of training evaluations is missing.
"""
import json
import time
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from router_v1.core import fit_tree, predict as v1_predict
from router_v2.methods import candidates as v2_candidates
from .data import load, subset, splits_for, pareto_models, OUT, X4_NAMES
from .tree import Prepared, fit, predict, rules, root_candidates
from .routers import RegressCompare, LabelTree, RouteLLM, Cascade, embed_cost, LLM_ROUTER_PRICE, EMBED_PRICE
from .impute import mask_mcar, mean_impute, opt_knn, svd_impute, impute_cost

LAMBDAS = [0.0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8]
ROB_L = [0.1, 0.2]
LEAF_FRACS = [0.01, 0.025, 0.05, 0.10]
SEEDS = ['v1', 1, 2, 3, 4]
N_PC_TREE, N_PC_RC = 5, 32
TAU_GRID = np.round(np.arange(0.5, 0.96, 0.05), 2)
QUALITY_TOLERANCE = 0.01
BOOT_REPS, BOOT_SEED = 2000, 20261123


def reward(q, c, lam, ref):
    return q - lam * c / ref


def metrics(q, c, rc, tasks, lam, ref, oracle):
    tot = c + rc
    r = q - lam * tot / ref
    tb = pd.DataFrame({'t': tasks, 'q': q, 'c': tot}).groupby('t').mean()
    return {'quality': q.mean(), 'cost_per_1000_usd': 1000 * tot.mean(), 'router_cost_per_1000_usd': 1000 * rc.mean(),
            'reward': r.mean(), 'oracle_regret': (oracle - r).mean(),
            'task_balanced_quality': tb.q.mean(), 'task_balanced_cost_per_1000_usd': 1000 * tb.c.mean()}


def uses_embedding(tree):
    """True when any split of a policy tree reads an embedding component (feature index >= 4)."""
    if 'model' in tree:
        return False
    return tree['feature'] >= 4 or uses_embedding(tree['left']) or uses_embedding(tree['right'])


def choose_leaf(trees, F_va, R_va, embedding_penalty=None):
    """Best validation reward; charge embedding overhead only for trees using it.

    R_va excludes embedding cost when embedding_penalty is supplied.
    Ties favor larger minimum leaves.
    """
    best = None
    for ml in sorted(trees, reverse=True):
        a = predict(trees[ml], F_va)
        v = R_va[np.arange(len(a)), a].mean()
        if embedding_penalty is not None and uses_embedding(trees[ml]):
            v -= np.asarray(embedding_penalty).mean()
        if best is None or v > best[0] + 1e-12:
            best = (v, ml, trees[ml])
    return best


class Split:
    """Everything fitted once per split: action set, PCA, feature matrices, baselines."""

    def __init__(self, d, seed):
        s = splits_for(d, seed)
        self.tr, self.va, self.te = (subset(d, s == k) for k in ['train', 'validation', 'test'])
        self.models = list(d['models'])
        self.A = pareto_models(self.tr['q'], self.tr['c'])
        self.names = [self.models[m] for m in self.A]
        self.g4 = self.models.index('GPT-4')
        self.ref = self.tr['c'][:, self.g4].mean()
        self.pca = PCA(n_components=N_PC_RC, random_state=0).fit(self.tr['emb'])
        for part in (self.tr, self.va, self.te):
            pcs = self.pca.transform(part['emb'])
            part['F4'] = part['x4'].astype(float)
            part['Ft'] = np.hstack([part['x4'], pcs[:, :N_PC_TREE]])
            part['Frc'] = np.hstack([part['x4'], pcs])
            part['qa'] = part['q'][:, self.A]
            part['ca'] = part['c'][:, self.A]
            part['emb_cost'] = embed_cost(part['prompt_tokens'])
        self.feat_names = X4_NAMES + [f'embedding_pc{i + 1}' for i in range(N_PC_TREE)]
        self.prep4 = Prepared(self.tr['F4'])
        self.prept = Prepared(self.tr['Ft'])
        self.rc = RegressCompare().fit(self.tr['Frc'], self.tr['qa'], self.tr['ca'])
        strong = int(np.argmax(self.tr['qa'].mean(0)))
        weak = max((m for m in range(len(self.A)) if m != strong), key=lambda m: self.tr['qa'][:, m].mean())
        self.rl = RouteLLM(weak, strong).fit(np.hstack([self.tr['emb'], _z(self.tr['F4'])]), self.tr['qa'])
        self.cas = Cascade(range(len(self.A))).fit(self.tr['Ft'], self.tr['response_length'][:, self.A],
                                                   self.tr['answer_hash'][:, self.A], self.tr['qa'])


def _z(x):
    return np.log1p(np.abs(x)) * np.sign(x)


def route_all(S, lam):
    """Every policy's actions (indices into S.A) and router cost on validation and test."""
    tr, va, te, ref = S.tr, S.va, S.te, S.ref
    Rtr = reward(tr['qa'], tr['ca'], lam, ref)
    Rtr_e = Rtr - lam * tr['emb_cost'][:, None] / ref
    Rva = reward(va['qa'], va['ca'], lam, ref)
    Rva_e = Rva - lam * va['emb_cost'][:, None] / ref
    ml_grid = [max(1, int(np.ceil(f * len(Rtr)))) for f in LEAF_FRACS]
    pol, info = {}, {}
    zero_va, zero_te = np.zeros(len(va['qa'])), np.zeros(len(te['qa']))

    t0 = time.perf_counter()
    trees = fit(S.prept, Rtr_e, ml_grid)
    info['opt_seconds'] = time.perf_counter() - t0
    v, ml, opt = choose_leaf(trees, va['Ft'], Rva, embedding_penalty=lam * va['emb_cost'] / ref)
    info.update(opt_tree=opt, opt_leaf=ml, opt_val_reward=v)
    e = uses_embedding(opt)
    info['opt_uses_embedding'] = e
    pol['OPT (features + embeddings)'] = (predict(opt, va['Ft']), predict(opt, te['Ft']),
                                          va['emb_cost'] * e, te['emb_cost'] * e)

    trees4 = fit(S.prep4, Rtr, ml_grid)
    _, ml4, opt4 = choose_leaf(trees4, va['F4'], Rva)
    info.update(opt4_tree=opt4)
    pol['OPT (prompt features only)'] = (predict(opt4, va['F4']), predict(opt4, te['F4']), zero_va, zero_te)

    gtrees = fit(S.prept, Rtr_e, ml_grid, greedy=True)
    _, _, gr = choose_leaf(gtrees, va['Ft'], Rva, embedding_penalty=lam * va['emb_cost'] / ref)
    e = uses_embedding(gr)
    pol['Greedy tree (features + embeddings)'] = (predict(gr, va['Ft']), predict(gr, te['Ft']), va['emb_cost'] * e, te['emb_cost'] * e)

    cand = v2_candidates(tr['F4'], [0, 1, 2, 3])
    best2 = None
    for ml in sorted(ml_grid, reverse=True):
        t2 = fit_tree(tr['F4'], Rtr, cand, 2, ml)
        a = v1_predict(t2, va['F4']); v2 = Rva[np.arange(len(a)), a].mean()
        if best2 is None or v2 > best2[0] + 1e-12:
            best2 = (v2, t2)
    pol['OPT (V2 class: quartile thresholds)'] = (v1_predict(best2[1], va['F4']), v1_predict(best2[1], te['F4']), zero_va, zero_te)

    bf = int(Rtr.mean(0).argmax())
    pol['Best fixed model (train)'] = (np.full(len(va['qa']), bf), np.full(len(te['qa']), bf), zero_va, zero_te)
    for j, name in enumerate(S.names):
        pol['Always ' + name] = (np.full(len(va['qa']), j), np.full(len(te['qa']), j), zero_va, zero_te)
    info['best_fixed'] = S.names[bf]

    pol['Regress-and-compare (HAIM-style)'] = (S.rc.route(va['Frc'], lam, ref), S.rc.route(te['Frc'], lam, ref),
                                               va['emb_cost'], te['emb_cost'])

    best_lt = None
    for ml in sorted(ml_grid, reverse=True):
        lt = LabelTree(2, ml).fit(tr['Ft'], Rtr_e)
        a = lt.route(va['Ft']); v3 = Rva_e[np.arange(len(a)), a].mean()
        if best_lt is None or v3 > best_lt[0] + 1e-12:
            best_lt = (v3, lt)
    e = bool((best_lt[1].clf.tree_.feature >= 4).any())
    pol['Label tree (CART)'] = (best_lt[1].route(va['Ft']), best_lt[1].route(te['Ft']), va['emb_cost'] * e, te['emb_cost'] * e)

    pva = S.rl.prob(np.hstack([va['emb'], _z(va['F4'])])); pte = S.rl.prob(np.hstack([te['emb'], _z(te['F4'])]))
    best_tau = max(TAU_GRID, key=lambda t: Rva_e[np.arange(len(pva)), S.rl.route(pva, t)].mean())
    info['routellm_tau'] = float(best_tau)
    pol['RouteLLM-style classifier'] = (S.rl.route(pva, best_tau), S.rl.route(pte, best_tau), va['emb_cost'], te['emb_cost'])
    info['routellm_pair'] = (S.names[S.rl.weak], S.names[S.rl.strong])
    return pol, info, Rva


def cascade_eval(S, lam):
    """Choose chain + thresholds on validation, return validation/test outcomes."""
    va, te, ref = S.va, S.te, S.ref
    best = None
    pv = {}
    for chain in S.cas.chains():
        pv[tuple(chain)] = S.cas.probs(va['Ft'], va['response_length'][:, S.A], va['answer_hash'][:, S.A], chain)
        for taus in __import__('itertools').product(TAU_GRID, repeat=len(chain) - 1):
            qq, cc, _ = Cascade.run(chain, pv[tuple(chain)], taus, va['qa'], va['ca'], va['response_length'][:, S.A], va['prompt_tokens'])
            v = (qq - lam * cc / ref).mean()
            if best is None or v > best[0] + 1e-12:
                best = (v, chain, taus)
    _, chain, taus = best
    pt = S.cas.probs(te['Ft'], te['response_length'][:, S.A], te['answer_hash'][:, S.A], chain)
    qq, cc, final = Cascade.run(chain, pt, taus, te['qa'], te['ca'], te['response_length'][:, S.A], te['prompt_tokens'])
    # Perfect-verifier cascade on the same chain: an idealized reference, not a reward upper bound.
    perfect = [(te['qa'][:, m] == 1).astype(float) for m in chain[:-1]]
    qo, co, fo = Cascade.run(chain, perfect, [0.5] * (len(chain) - 1), te['qa'], te['ca'], te['response_length'][:, S.A], te['prompt_tokens'])
    return dict(chain=[S.names[m] for m in chain], taus=[float(t) for t in taus], q=qq, c=cc, final=final,
                q_or=qo, c_or=co, final_or=fo)


def run_main(d):
    rows, det = [], {}
    for seed in SEEDS:
        S = Split(d, seed)
        te = S.te
        det[str(seed)] = {'S': S, 'lam': {}}
        for lam in LAMBDAS:
            pol, info, Rva = route_all(S, lam)
            cas = cascade_eval(S, lam)
            Rte = reward(te['qa'], te['ca'], lam, S.ref)
            oracle = Rte.max(1)
            outs = {}
            for name, (ava, ate, rva, rte) in pol.items():
                i = np.arange(len(ate))
                outs[name] = (te['qa'][i, ate], te['ca'][i, ate], rte, np.bincount(ate, minlength=len(S.A)) / len(ate))
            w = np.bincount(pol['OPT (features + embeddings)'][0], minlength=len(S.A)) / len(Rva)
            outs['Random mixture'] = (te['qa'] @ w, te['ca'] @ w, np.zeros(len(te['qa'])), w)
            outs['FrugalGPT-style cascade'] = (cas['q'], cas['c'], np.zeros(len(te['qa'])),
                                               np.bincount(cas['final'], minlength=len(S.A)) / len(te['qa']))
            outs['Cascade with oracle verifier (bound)'] = (cas['q_or'], cas['c_or'], np.zeros(len(te['qa'])),
                                                            np.bincount(cas['final_or'], minlength=len(S.A)) / len(te['qa']))
            ia = Rte.argmax(1); i = np.arange(len(ia))
            outs['Oracle (bound)'] = (te['qa'][i, ia], te['ca'][i, ia], np.zeros(len(ia)), np.bincount(ia, minlength=len(S.A)) / len(ia))
            for name, (qq, cc, rc, sh) in outs.items():
                row = {'seed': str(seed), 'lambda': lam, 'method': name, 'n_test': len(qq),
                       **metrics(qq, cc, rc, te['task'], lam, S.ref, oracle),
                       **{f'share_{n}': float(v) for n, v in zip(S.names, sh)}}
                rows.append(row)
            det[str(seed)]['lam'][lam] = dict(info=info, cascade={k: cas[k] for k in ['chain', 'taus']}, outs=outs,
                                               val_q=_val_quality(S, pol['OPT (features + embeddings)'][0]),
                                               val_c=_val_cost(S, pol['OPT (features + embeddings)'][0],
                                                               pol['OPT (features + embeddings)'][2]))
        print('seed', seed, 'done', flush=True)
    return pd.DataFrame(rows), det


def _val_quality(S, a):
    return S.va['qa'][np.arange(len(a)), a].mean()


def _val_cost(S, a, router_cost):
    """Validation cost under the same policy-specific accounting as test evaluation."""
    return (S.va['ca'][np.arange(len(a)), a] + router_cost).mean()


def bootstrap(det, comps):
    S = det['S']; tasks = S.te['task']
    groups = [np.flatnonzero(tasks == t) for t in sorted(set(tasks))]
    rng = np.random.default_rng(BOOT_SEED)
    idx = [np.concatenate([rng.choice(g, len(g), replace=True) for g in groups]) for _ in range(BOOT_REPS)]
    out = []
    for lam, L in det['lam'].items():
        q0, c0, r0, _ = L['outs']['OPT (features + embeddings)']
        v0 = q0 - lam * (c0 + r0) / S.ref
        for comp in comps:
            q1, c1, r1, _ = L['outs'][comp]
            diff = v0 - (q1 - lam * (c1 + r1) / S.ref)
            b = np.array([diff[k].mean() for k in idx])
            lo, hi = np.quantile(b, [.025, .975])
            out.append({'lambda': lam, 'comparison': 'OPT (features + embeddings) minus ' + comp,
                        'mean_difference': diff.mean(), 'ci95_low': lo, 'ci95_high': hi})
    return pd.DataFrame(out)


def imputation_experiment(S, rates=(0.25, 0.5, 0.75), lams=ROB_L):
    """Hide training evaluations completely at random, impute, train OPT, evaluate on observed test scores."""
    tr, te, ref = S.tr, S.te, S.ref
    Q, C, side = tr['qa'], tr['ca'], S.pca.transform(tr['emb'])[:, :16]
    rows, err = [], []
    for rate in rates:
        obs = mask_mcar(Q.shape, rate, seed=int(rate * 1000))
        hidden = ~obs
        Cimp = impute_cost(C, obs, tr['prompt_tokens'])
        t0 = time.perf_counter(); Wk, trace = opt_knn(Q, obs, side); tk = time.perf_counter() - t0
        imps = {'Mean imputation': mean_impute(Q, obs), 'opt.knn (Lecture 20)': Wk, 'SVD imputation': svd_impute(Q, obs, side)}
        for name, W in imps.items():
            err.append({'missing_rate': rate, 'method': name, 'mae_hidden_cells': np.abs(W[hidden] - Q[hidden]).mean(),
                        'accuracy_hidden_cells_rounded': ((W[hidden] >= .5) == (Q[hidden] == 1)).mean(),
                        'seconds': tk if name.startswith('opt.knn') else np.nan,
                        'objective_first_last': f'{trace[0]:.1f} -> {trace[-1]:.1f}' if name.startswith('opt.knn') else ''})
        cc_rows = obs.all(1)
        for lam in lams:
            Rte = reward(te['qa'], te['ca'], lam, ref)
            ml = max(1, int(np.ceil(0.025 * len(Q))))
            full = fit(S.prept, reward(Q, C, lam, ref), [ml])[ml]
            variants = {'Fully observed (reference)': full}
            for name, W in imps.items():
                variants[name] = fit(S.prept, reward(W, Cimp, lam, ref), [ml])[ml]
            if cc_rows.sum() >= 4 * ml:
                variants['Complete cases only'] = fit(Prepared(tr['Ft'][cc_rows]), reward(Q[cc_rows], C[cc_rows], lam, ref), [ml])[ml]
            for name, tree in variants.items():
                a = predict(tree, te['Ft'])
                rows.append({'missing_rate': rate, 'lambda': lam, 'method': name,
                             'complete_case_rows': int(cc_rows.sum()),
                             'test_reward': Rte[np.arange(len(a)), a].mean() - lam * te['emb_cost'].mean() / ref,
                             'test_quality': te['qa'][np.arange(len(a)), a].mean()})
            if cc_rows.sum() < 4 * ml:
                rows.append({'missing_rate': rate, 'lambda': lam, 'method': 'Complete cases only',
                             'complete_case_rows': int(cc_rows.sum()), 'test_reward': np.nan, 'test_quality': np.nan})
    return pd.DataFrame(rows), pd.DataFrame(err)


def lofo(d, lams=ROB_L):
    rows = []
    split = d['v1']
    for fam in sorted(set(d['family'])):
        held = d['family'] == fam
        if held.sum() < 200:
            continue
        dd = dict(d); dd['v1'] = np.where(held, 'test', np.where(split == 'test', 'excluded', split))
        S = Split(dd, 'v1')
        for lam in lams:
            pol, info, _ = route_all(S, lam)
            Rte = reward(S.te['qa'], S.te['ca'], lam, S.ref)
            for name in ['OPT (features + embeddings)', 'OPT (prompt features only)', 'Best fixed model (train)',
                         'Regress-and-compare (HAIM-style)', 'RouteLLM-style classifier']:
                a, rc = pol[name][1], pol[name][3]
                i = np.arange(len(a))
                rows.append({'held_out_family': fam, 'n_eval': len(a), 'lambda': lam, 'method': name,
                             'quality': S.te['qa'][i, a].mean(), 'reward': (Rte[i, a] - lam * rc / S.ref).mean()})
        print('lofo', fam, flush=True)
    return pd.DataFrame(rows)


def ablation(S, lams=ROB_L):
    tr, va, te, ref = S.tr, S.va, S.te, S.ref
    pc_tr, pc_va, pc_te = (S.pca.transform(p['emb']) for p in (tr, va, te))
    sets = {'4 prompt features': (4, 0), '4 features + 2 PCs': (4, 2), '4 features + 5 PCs': (4, 5),
            '4 features + 10 PCs': (4, 10), '5 PCs only': (0, 5)}
    rows = []
    for name, (nx, npc) in sets.items():
        Ftr = np.hstack([tr['x4'][:, :nx], pc_tr[:, :npc]]); Fva = np.hstack([va['x4'][:, :nx], pc_va[:, :npc]])
        Fte = np.hstack([te['x4'][:, :nx], pc_te[:, :npc]])
        ec = (lambda p: p['emb_cost']) if npc else (lambda p: np.zeros(len(p['qa'])))
        prep = Prepared(Ftr)
        for lam in lams:
            Rtr = reward(tr['qa'], tr['ca'], lam, ref) - lam * ec(tr)[:, None] / ref
            Rva = reward(va['qa'], va['ca'], lam, ref) - lam * ec(va)[:, None] / ref
            Rte = reward(te['qa'], te['ca'], lam, ref) - lam * ec(te)[:, None] / ref
            trees = fit(prep, Rtr, [max(1, int(np.ceil(f * len(Rtr)))) for f in LEAF_FRACS])
            _, _, t = choose_leaf(trees, Fva, Rva)
            a = predict(t, Fte)
            bf = int(Rtr.mean(0).argmax())
            rows.append({'features': name, 'lambda': lam, 'test_reward': Rte[np.arange(len(a)), a].mean(),
                         'gain_vs_best_fixed': Rte[np.arange(len(a)), a].mean() - reward(te['qa'], te['ca'], lam, ref)[:, bf].mean()})
    return pd.DataFrame(rows)


def checks(d, S):
    """(a) finer root grid; (b) all 11 models as actions instead of the Pareto frontier."""
    rows = []
    tr, va, te, ref = S.tr, S.va, S.te, S.ref
    for lam in ROB_L:
        R = reward(tr['qa'], tr['ca'], lam, ref) - lam * tr['emb_cost'][:, None] / ref
        ml = max(1, int(np.ceil(0.025 * len(R))))
        a = fit(S.prept, R, [ml])[ml]
        b = fit(S.prept, R, [ml], roots=root_candidates(S.prept, np.linspace(0.005, 0.995, 199)))[ml]
        rows.append({'check': 'root grid 1% vs 0.5%', 'lambda': lam, 'train_reward_a': a['score'] / len(R),
                     'train_reward_b': b['score'] / len(R)})
        Rall = reward(tr['q'], tr['c'], lam, ref) - lam * tr['emb_cost'][:, None] / ref
        t11 = fit(S.prept, Rall, [ml])[ml]
        x = predict(t11, te['Ft']); y = predict(a, te['Ft'])
        Rte_all = reward(te['q'], te['c'], lam, ref); Rte = reward(te['qa'], te['ca'], lam, ref)
        rows.append({'check': 'actions: all 11 models vs Pareto frontier', 'lambda': lam,
                     'train_reward_a': a['score'] / len(R), 'train_reward_b': t11['score'] / len(Rall),
                     'test_reward_a': Rte[np.arange(len(y)), y].mean(), 'test_reward_b': Rte_all[np.arange(len(x)), x].mean()})
    return pd.DataFrame(rows)


def router_cost_sensitivity(det):
    """RouteLLM implemented as a small LLM ($0.20/M input tokens) instead of an embedding classifier."""
    S = det['S']; rows = []
    for lam, L in det['lam'].items():
        q, c, rc, _ = L['outs']['RouteLLM-style classifier']
        llm_rc = S.te['prompt_tokens'] * LLM_ROUTER_PRICE
        for name, r in [('embedding classifier ($0.10/M tokens)', rc), ('small-LLM router ($0.20/M tokens)', llm_rc)]:
            rows.append({'lambda': lam, 'router': name, 'router_cost_per_1000_usd': 1000 * r.mean(),
                         'reward': (q - lam * (c + r) / S.ref).mean()})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    d_all = load()
    d = subset(d_all, d_all['binary'] & d_all['complete'])
    audit = {'rows_after_dedup': int(len(d_all['q'])), 'models': list(d_all['models']),
             'missing_score_cells': int(np.isnan(d_all['q']).sum()),
             'missing_cells_per_model': dict(zip(d_all['models'], np.isnan(d_all['q']).sum(0).astype(int).tolist())),
             'binary_complete_rows': int(len(d['q'])),
             'model_mean_quality_cost_primary': {m: [float(np.nanmean(d['q'][:, j])), float(1000 * np.nanmean(d['c'][:, j]))]
                                                 for j, m in enumerate(d['models'])}}
    m, det = run_main(d)
    m.to_csv(OUT / 'test_metrics_all_seeds.csv', index=False)
    S = det['v1']['S']
    audit['pareto_frontier_v1_split'] = S.names
    audit['split_sizes_v1'] = {k: int(len(getattr(S, k)['q'])) for k in ['tr', 'va', 'te']}
    (OUT / 'data_audit_v3.json').write_text(json.dumps(audit, indent=2) + '\n')
    comps = ['Best fixed model (train)', 'Always GPT-4', 'OPT (prompt features only)', 'OPT (V2 class: quartile thresholds)',
             'Greedy tree (features + embeddings)', 'Regress-and-compare (HAIM-style)', 'RouteLLM-style classifier',
             'FrugalGPT-style cascade', 'Random mixture', 'Label tree (CART)']
    bootstrap(det['v1'], comps).to_csv(OUT / 'paired_bootstrap_v1split.csv', index=False)

    ops, trees, setup = [], [], []
    for seed, D in det.items():
        S = D['S']
        target = S.va['qa'][:, S.names.index('GPT-4')].mean() - QUALITY_TOLERANCE
        ok = [l for l in LAMBDAS if D['lam'][l]['val_q'] >= target]
        lam = min(ok, key=lambda l: D['lam'][l]['val_c']) if ok else 0.0
        sub = m[(m.seed == seed) & (m['lambda'] == lam)].set_index('method')
        o, g = sub.loc['OPT (features + embeddings)'], sub.loc['Always GPT-4']
        ops.append({'seed': seed, 'chosen_lambda': lam, 'opt_quality': o.quality, 'gpt4_quality': g.quality,
                    'quality_change': o.quality - g.quality, 'opt_cost_per_1000_usd': o.cost_per_1000_usd,
                    'gpt4_cost_per_1000_usd': g.cost_per_1000_usd,
                    'cost_saving_pct': 100 * (1 - o.cost_per_1000_usd / g.cost_per_1000_usd),
                    **{c: o[c] for c in sub.columns if c.startswith('share_')}})
        for l in LAMBDAS:
            info = D['lam'][l]['info']
            trees.append(f"## seed {seed} | lambda {l} | min leaf {info['opt_leaf']} | actions {S.names}"
                         + (' | OPERATING POINT' if l == lam else '') + '\n'
                         + rules(info['opt_tree'], S.feat_names, S.names)
                         + f"-- prompt-features-only OPT:\n" + rules(info['opt4_tree'], X4_NAMES, S.names))
            setup.append({'seed': seed, 'lambda': l, 'best_fixed': info['best_fixed'], 'opt_min_leaf': info['opt_leaf'],
                          'opt_fit_seconds': info['opt_seconds'], 'routellm_pair': ' vs '.join(info['routellm_pair']),
                          'routellm_tau': info['routellm_tau'], 'cascade_chain': ' -> '.join(D['lam'][l]['cascade']['chain']),
                          'cascade_thresholds': D['lam'][l]['cascade']['taus']})
    pd.DataFrame(ops).to_csv(OUT / 'operating_points.csv', index=False)
    lam_v1 = float(pd.DataFrame(ops).set_index('seed').loc['v1', 'chosen_lambda'])
    S1 = det['v1']['S']
    L1 = det['v1']['lam'][0.1]
    (OUT / 'readable_tree.json').write_text(json.dumps({'lambda': 0.1, 'tree': L1['info']['opt4_tree'],
                                                        'feature_names': X4_NAMES, 'models': S1.names}, indent=1))
    fam_rows = []
    for name in ['OPT (prompt features only)', 'OPT (features + embeddings)', 'Always GPT-4']:
        q_, c_, rc_, _ = L1['outs'][name]
        a_ = {'OPT (prompt features only)': predict(L1['info']['opt4_tree'], S1.te['F4']),
              'OPT (features + embeddings)': predict(L1['info']['opt_tree'], S1.te['Ft']),
              'Always GPT-4': np.full(len(q_), S1.names.index('GPT-4'))}[name]
        for fam in sorted(set(S1.te['family'])):
            k = S1.te['family'] == fam
            fam_rows.append({'lambda': 0.1, 'method': name, 'family': fam, 'n': int(k.sum()), 'quality': q_[k].mean(),
                             'cost_per_1000_usd': 1000 * (c_[k] + rc_[k]).mean(),
                             **{f'share_{n}': float((a_[k] == j).mean()) for j, n in enumerate(S1.names)}})
    pd.DataFrame(fam_rows).to_csv(OUT / 'family_routing_lambda0.1.csv', index=False)
    (OUT / 'operating_tree.json').write_text(json.dumps({'lambda': lam_v1, 'tree': det['v1']['lam'][lam_v1]['info']['opt_tree'],
                                                         'feature_names': S1.feat_names, 'models': S1.names}, indent=1))
    pd.DataFrame(setup).to_csv(OUT / 'policy_setup.csv', index=False)
    (OUT / 'learned_trees.txt').write_text('\n'.join(trees))
    router_cost_sensitivity(det['v1']).to_csv(OUT / 'router_cost_sensitivity.csv', index=False)

    S = det['v1']['S']
    imp, err = imputation_experiment(S)
    imp.to_csv(OUT / 'imputation_routing.csv', index=False); err.to_csv(OUT / 'imputation_accuracy.csv', index=False)
    print('imputation done', flush=True)
    ablation(S).to_csv(OUT / 'feature_ablation.csv', index=False)
    checks(d, S).to_csv(OUT / 'search_checks.csv', index=False)
    print('checks done', flush=True)
    lofo(d).to_csv(OUT / 'leave_one_family_out.csv', index=False)
    (OUT / 'run_record.json').write_text(json.dumps({
        'lambdas': LAMBDAS, 'leaf_fracs': LEAF_FRACS, 'seeds': [str(s) for s in SEEDS], 'pcs_tree': N_PC_TREE,
        'pcs_regress': N_PC_RC, 'tau_grid': TAU_GRID.tolist(), 'embed_price_per_token': EMBED_PRICE,
        'llm_router_price_per_token': LLM_ROUTER_PRICE, 'runtime_seconds': time.perf_counter() - t0}, indent=2) + '\n')
    from .figures import make_all
    make_all()
    print('done in', round(time.perf_counter() - t0), 's')


if __name__ == '__main__':
    main()
