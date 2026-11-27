"""RouterBench V2: completes the proposal's study design on top of the frozen V1 data.

    python -m router_v2.run            # all experiments -> results/router_v2/

Changes relative to V1 (all specified in the proposal):
  * primary population = tasks whose scores are binary correctness (V1 used all tasks);
    the V1 all-task population is kept as a secondary analysis
  * minimum leaf size selected on validation data (V1 fixed it at 5%)
  * regress-and-compare and 'predict-the-best-model' label-tree baselines
  * operating point chosen on validation data
  * five repeated task-stratified 60/20/20 splits (V1: one split)
  * leave-one-benchmark-family-out transfer, feature ablations, alternative cost ratios,
    depth-3 / finer-threshold check of global vs greedy search
"""
import json
import time
import numpy as np
import pandas as pd
from .data import OUT, MODELS, FEATURES, load_pool, allocate, subset
from .methods import candidates, fit_tree, predict, RegressCompare, LabelTree, rewards, outcome

LAMBDAS = [0.0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8]
LEAF_FRACS = [0.01, 0.025, 0.05, 0.10]
SEEDS = ['v1', 1, 2, 3, 4]          # 'v1' = the V1 split restricted to the population
QUALITY_TOLERANCE = 0.01            # operating point: within 1 point of Always-GPT-4 on validation
BOOT_REPS, BOOT_SEED = 2000, 20261123
ALL_F = [0, 1, 2, 3]


def splits_for(pop, seed):
    if seed == 'v1':
        return pop['v1']
    return allocate(pop['tasks'], 1000 + seed)


def metrics(q, c, tasks, lam, ref, oracle_r):
    r = q - lam * c / ref
    tb = pd.DataFrame({'t': tasks, 'q': q, 'c': c}).groupby('t').mean()
    return {'quality': q.mean(), 'cost_per_1000_usd': 1000 * c.mean(), 'reward': r.mean(),
            'oracle_regret': (oracle_r - r).mean(),
            'task_balanced_quality': tb.q.mean(), 'task_balanced_cost_per_1000_usd': 1000 * tb.c.mean()}


def tree_rules(node, prefix=''):
    if 'model' in node:
        return f"{prefix}-> {MODELS[node['model']]} (train n={node['n']:,})\n"
    s = f"{prefix}if {FEATURES[node['feature']]} <= {node['threshold']:.4g}:\n"
    s += tree_rules(node['left'], prefix + '    ')
    s += f"{prefix}else:\n" + tree_rules(node['right'], prefix + '    ')
    return s


def select_tree(xtr, rtr, xva, rva, cand, depth, greedy=False):
    """Fit on training data for each min-leaf fraction; keep the best validation reward
    (ties -> larger leaves = simpler)."""
    best = None
    for frac in sorted(LEAF_FRACS, reverse=True):
        ml = max(1, int(np.ceil(frac * len(xtr))))
        t0 = time.perf_counter()
        tree = fit_tree(xtr, rtr, cand, depth, ml, greedy=greedy)
        secs = time.perf_counter() - t0
        a = predict(tree, xva)
        v = rva[np.arange(len(a)), a].mean()
        if best is None or v > best[0] + 1e-12:
            best = (v, tree, frac, secs)
    return best


def run_population(pool, name, seeds, features=ALL_F, keep_detail=False):
    """Main pipeline for one population. Returns test metrics rows (+ details)."""
    rows, detail = [], {}
    for seed in seeds:
        split = splits_for(pool, seed)
        tr, va, te = (subset(pool, split == s) for s in ['train', 'validation', 'test'])
        ref = tr['c'][:, 2].mean()
        cand = candidates(tr['x'], features)
        rc = RegressCompare(features, seed=0).fit(tr['x'], tr['q'], tr['c'])
        per_lambda = {}
        for lam in LAMBDAS:
            rtr, rva, rte = (rewards(d['q'], d['c'], lam, ref) for d in (tr, va, te))
            oracle = rte.max(axis=1)
            pol = {}
            v_opt, opt, opt_frac, opt_secs = select_tree(tr['x'], rtr, va['x'], rva, cand, 2)
            v_gr, gr, gr_frac, gr_secs = select_tree(tr['x'], rtr, va['x'], rva, cand, 2, greedy=True)
            pol['OPT'] = predict(opt, te['x'])
            pol['Greedy tree'] = predict(gr, te['x'])
            best_fixed = int(rtr.mean(axis=0).argmax())
            pol['Best fixed (train)'] = np.full(len(te['x']), best_fixed)
            for j, m in enumerate(MODELS):
                pol['Always ' + m] = np.full(len(te['x']), j)
            pol['Regress-and-compare'] = rc.route(te['x'], lam, ref)
            # label tree: pick min leaf on validation as for OPT
            best_lt = None
            for frac in sorted(LEAF_FRACS, reverse=True):
                lt = LabelTree(features, 2, max(1, int(np.ceil(frac * len(tr['x']))))).fit(tr['x'], rtr)
                a = lt.route(va['x']); v = rva[np.arange(len(a)), a].mean()
                if best_lt is None or v > best_lt[0] + 1e-12:
                    best_lt = (v, lt)
            pol['Label tree (CART)'] = best_lt[1].route(te['x'])
            pol['Oracle'] = rte.argmax(axis=1)
            for meth, a in pol.items():
                qq, cc = outcome(te['q'], te['c'], a)
                shares = np.bincount(a, minlength=3) / len(a)
                rows.append({'population': name, 'seed': str(seed), 'lambda': lam, 'method': meth,
                             'n_test': len(a), **metrics(qq, cc, te['tasks'], lam, ref, oracle),
                             **{f'share_{m}': s for m, s in zip(MODELS, shares)}})
            # validation-proportion random mixture (analytic expectation)
            w = np.bincount(predict(opt, va['x']), minlength=3) / len(va['x'])
            qq, cc = te['q'] @ w, te['c'] @ w
            rows.append({'population': name, 'seed': str(seed), 'lambda': lam, 'method': 'Random mixture',
                         'n_test': len(qq), **metrics(qq, cc, te['tasks'], lam, ref, oracle),
                         **{f'share_{m}': s for m, s in zip(MODELS, w)}})
            rows[-1 - len(pol)]['min_leaf_frac'] = opt_frac
            rows[-1 - len(pol)].update(depth=opt['depth'], leaves=opt['leaves'], fit_seconds=opt_secs)
            per_lambda[lam] = dict(opt=opt, greedy=gr, opt_frac=opt_frac, gr_frac=gr_frac, pol=pol,
                                   val_reward_opt=v_opt, best_fixed=best_fixed,
                                   val_q=va['q'][np.arange(len(va['x'])), predict(opt, va['x'])].mean(),
                                   val_c=va['c'][np.arange(len(va['x'])), predict(opt, va['x'])].mean())
        # operating point chosen on validation only
        target = va['q'][:, 2].mean() - QUALITY_TOLERANCE
        ok = [l for l in LAMBDAS if per_lambda[l]['val_q'] >= target]
        op = min(ok, key=lambda l: per_lambda[l]['val_c']) if ok else 0.0
        detail[str(seed)] = dict(split=split, tr=tr, va=va, te=te, ref=ref, per_lambda=per_lambda,
                                 operating_lambda=op, cand=cand)
    return pd.DataFrame(rows), detail


def bootstrap(det, comparators, lambdas, name):
    te, ref = det['te'], det['ref']
    tasks = te['tasks']
    groups = [np.flatnonzero(tasks == t) for t in sorted(set(tasks))]
    rng = np.random.default_rng(BOOT_SEED)
    idx_list = [np.concatenate([rng.choice(g, len(g), replace=True) for g in groups]) for _ in range(BOOT_REPS)]
    out = []
    for lam in lambdas:
        pl = det['per_lambda'][lam]['pol']
        qo, co = outcome(te['q'], te['c'], pl['OPT'])
        for comp in comparators:
            qb, cb = outcome(te['q'], te['c'], pl[comp])
            for metric, d in [('quality', qo - qb), ('cost_per_1000_usd', 1000 * (co - cb)),
                              ('reward', (qo - lam * co / ref) - (qb - lam * cb / ref))]:
                boot = np.array([d[i].mean() for i in idx_list])
                lo, hi = np.quantile(boot, [0.025, 0.975])
                out.append({'population': name, 'lambda': lam, 'comparison': f'OPT minus {comp}',
                            'metric': metric, 'mean_difference': d.mean(), 'ci95_low': lo, 'ci95_high': hi})
    return pd.DataFrame(out)


def leave_one_family_out(pool, lambdas):
    rows = []
    split = pool['v1']
    fams = [f for f in sorted(set(pool['family'])) if (pool['family'] == f).sum() >= 200]
    for fam in fams:
        held = pool['family'] == fam
        tr = subset(pool, ~held & (split == 'train'))
        va = subset(pool, ~held & (split == 'validation'))
        ev = subset(pool, held)                      # every prompt of the unseen family
        ref = tr['c'][:, 2].mean()
        cand = candidates(tr['x'], ALL_F)
        rc = RegressCompare(ALL_F).fit(tr['x'], tr['q'], tr['c'])
        for lam in lambdas:
            rtr, rva, rev = (rewards(d['q'], d['c'], lam, ref) for d in (tr, va, ev))
            _, opt, frac, _ = select_tree(tr['x'], rtr, va['x'], rva, cand, 2)
            bf = int(rtr.mean(axis=0).argmax())
            pols = {'OPT': predict(opt, ev['x']), 'Best fixed (other families)': np.full(len(ev['x']), bf),
                    'Always GPT-4': np.full(len(ev['x']), 2), 'Regress-and-compare': rc.route(ev['x'], lam, ref)}
            for meth, a in pols.items():
                qq, cc = outcome(ev['q'], ev['c'], a)
                rows.append({'held_out_family': fam, 'n_eval': len(a), 'lambda': lam, 'method': meth,
                             'quality': qq.mean(), 'cost_per_1000_usd': 1000 * cc.mean(),
                             'reward': (qq - lam * cc / ref).mean(),
                             'oracle_reward': rev.max(axis=1).mean(),
                             'share_GPT-4': (a == 2).mean()})
    return pd.DataFrame(rows)


ABLATIONS = {'All four features': [0, 1, 2, 3], 'Length only': [0], 'Digits only': [1],
             'Format only (code + MC)': [2, 3], 'Without length': [1, 2, 3],
             'Without multiple-choice': [0, 1, 2], 'Length + MC': [0, 3]}


def ablations(pool, seeds, lambdas):
    rows = []
    for seed in seeds:
        split = splits_for(pool, seed)
        tr, va, te = (subset(pool, split == s) for s in ['train', 'validation', 'test'])
        ref = tr['c'][:, 2].mean()
        for name, feats in ABLATIONS.items():
            cand = candidates(tr['x'], feats)
            for lam in lambdas:
                rtr, rva, rte = (rewards(d['q'], d['c'], lam, ref) for d in (tr, va, te))
                bf = rte[:, int(rtr.mean(axis=0).argmax())].mean()
                if not cand:
                    val = bf
                else:
                    _, opt, _, _ = select_tree(tr['x'], rtr, va['x'], rva, cand, 2)
                    a = predict(opt, te['x']); val = rte[np.arange(len(a)), a].mean()
                rows.append({'seed': str(seed), 'features': name, 'lambda': lam, 'test_reward': val,
                             'gain_vs_best_fixed': val - bf})
    return pd.DataFrame(rows)


def cost_ratio_sensitivity(pool, lambdas):
    """Re-price GPT-4 (cheaper frontier) and GPT-3.5, keep the original reference cost so
    lambda keeps its dollar meaning; refit and evaluate on the V1-split test set."""
    rows = []
    split = pool['v1']
    scenarios = {'Original prices': (1, 1, 1), 'GPT-4 at 50%': (1, 1, .5), 'GPT-4 at 25%': (1, 1, .25),
                 'GPT-3.5 at 200%': (1, 2, 1)}
    for name, scale in scenarios.items():
        p = dict(pool); p['c'] = pool['c'] * np.array(scale)
        tr, va, te = (subset(p, split == s) for s in ['train', 'validation', 'test'])
        ref = pool['c'][split == 'train'][:, 2].mean()
        cand = candidates(tr['x'], ALL_F)
        for lam in lambdas:
            rtr, rva, rte = (rewards(d['q'], d['c'], lam, ref) for d in (tr, va, te))
            _, opt, _, _ = select_tree(tr['x'], rtr, va['x'], rva, cand, 2)
            a = predict(opt, te['x']); bf = int(rtr.mean(axis=0).argmax())
            qq, cc = outcome(te['q'], te['c'], a)
            rows.append({'scenario': name, 'lambda': lam, 'opt_quality': qq.mean(),
                         'opt_cost_per_1000_usd': 1000 * cc.mean(), 'opt_reward': rte[np.arange(len(a)), a].mean(),
                         'best_fixed': MODELS[bf], 'best_fixed_reward': rte[:, bf].mean(),
                         'gain_vs_best_fixed': rte[np.arange(len(a)), a].mean() - rte[:, bf].mean(),
                         **{f'share_{m}': s for m, s in zip(MODELS, np.bincount(a, minlength=3) / len(a))}})
    return pd.DataFrame(rows)


def global_vs_greedy(pool, lambdas):
    """Richer tree classes, where global search has more room to beat greedy."""
    rows = []
    split = pool['v1']
    tr, va, te = (subset(pool, split == s) for s in ['train', 'validation', 'test'])
    ref = tr['c'][:, 2].mean()
    settings = {'depth 2, quartiles': (2, (0.25, 0.5, 0.75)),
                'depth 2, deciles': (2, tuple(np.round(np.arange(.1, 1, .1), 2))),
                'depth 3, quartiles': (3, (0.25, 0.5, 0.75)),
                'depth 3, quintiles': (3, (0.2, 0.4, 0.6, 0.8)),
                'depth 3, deciles': (3, tuple(np.round(np.arange(.1, 1, .1), 2)))}
    for name, (depth, lv) in settings.items():
        cand = candidates(tr['x'], ALL_F, lv)
        for lam in lambdas:
            rtr, rva, rte = (rewards(d['q'], d['c'], lam, ref) for d in (tr, va, te))
            res = {}
            for g in (False, True):
                t0 = time.perf_counter()
                v, tree, frac, _ = select_tree(tr['x'], rtr, va['x'], rva, cand, depth, greedy=g)
                secs = time.perf_counter() - t0
                a = predict(tree, te['x'])
                ml = max(1, int(np.ceil(frac * len(tr['x']))))
                res[g] = dict(train=fit_tree(tr['x'], rtr, cand, depth, ml, greedy=g)['score'] / len(tr['x']),
                              val=v, test=rte[np.arange(len(a)), a].mean(), leaves=tree['leaves'],
                              secs=secs, actions=a)
            rows.append({'tree_class': name, 'n_candidates': len(cand), 'lambda': lam,
                         'opt_train_reward': res[False]['train'], 'greedy_train_reward': res[True]['train'],
                         'opt_val_reward': res[False]['val'], 'greedy_val_reward': res[True]['val'],
                         'opt_test_reward': res[False]['test'], 'greedy_test_reward': res[True]['test'],
                         'opt_leaves': res[False]['leaves'], 'greedy_leaves': res[True]['leaves'],
                         'test_actions_identical': bool(np.array_equal(res[False]['actions'], res[True]['actions'])),
                         'opt_search_seconds': res[False]['secs'], 'greedy_search_seconds': res[True]['secs']})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    pool_all = load_pool()
    primary = subset(pool_all, pool_all['binary'])

    # ---- audit ----
    audit = {'all_rows': int(len(pool_all['x'])), 'binary_rows': int(len(primary['x'])),
             'excluded_nonbinary_rows': int((~pool_all['binary']).sum()),
             'binary_tasks': int(len(set(primary['tasks']))), 'all_tasks': int(len(set(pool_all['tasks']))),
             'excluded_nonbinary_tasks': sorted(set(pool_all['tasks'][~pool_all['binary']])),
             'primary_family_counts': pd.Series(primary['family']).value_counts().to_dict(),
             'missing_or_invalid_scores_costs': 0,
             'note': 'V1 prepared arrays retain only prompts with valid scores and costs for all three models; '
                     'exact normalized duplicates were removed in V1 (16 rows).'}
    for seed in SEEDS:
        s = splits_for(primary, seed)
        audit[f'primary_split_sizes_seed_{seed}'] = {k: int((s == k).sum()) for k in ['train', 'validation', 'test']}
    (OUT / 'data_audit_v2.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps(audit, indent=2))

    # ---- headroom (training data, V1 split) ----
    tr = subset(primary, primary['v1'] == 'train'); ref = tr['c'][:, 2].mean()
    head = []
    for lam in LAMBDAS:
        r = rewards(tr['q'], tr['c'], lam, ref)
        head.append({'lambda': lam, 'best_fixed': MODELS[int(r.mean(0).argmax())],
                     'best_fixed_reward': r.mean(0).max(), 'oracle_reward': r.max(1).mean(),
                     'headroom': r.max(1).mean() - r.mean(0).max(),
                     'share_prompts_all_three_correct': ((tr['q'] == 1).all(1)).mean(),
                     'share_prompts_all_three_wrong': ((tr['q'] == 0).all(1)).mean(),
                     'share_gpt4_only_correct': ((tr['q'][:, 2] == 1) & (tr['q'][:, :2] == 0).all(1)).mean()})
    pd.DataFrame(head).to_csv(OUT / 'training_headroom.csv', index=False)

    # ---- main experiments ----
    main_rows, det = run_population(primary, 'primary_binary', SEEDS)
    sec_rows, det_all = run_population(pool_all, 'secondary_all_tasks', SEEDS)
    metrics_df = pd.concat([main_rows, sec_rows], ignore_index=True)
    metrics_df.to_csv(OUT / 'test_metrics_all_seeds.csv', index=False)

    comps = ['Best fixed (train)', 'Always GPT-4', 'Greedy tree', 'Regress-and-compare',
             'Label tree (CART)', 'Random mixture']
    boot = pd.concat([bootstrap_with_mixture(det['v1'], comps, LAMBDAS, 'primary_binary'),
                      bootstrap_with_mixture(det_all['v1'], comps, LAMBDAS, 'secondary_all_tasks')])
    boot.to_csv(OUT / 'paired_bootstrap_v1split.csv', index=False)

    # operating points
    op_rows, rules = [], []
    for name, d in [('primary_binary', det), ('secondary_all_tasks', det_all)]:
        for seed, dd in d.items():
            lam = dd['operating_lambda']
            m = metrics_df[(metrics_df.population == name) & (metrics_df.seed == seed) & (metrics_df['lambda'] == lam)]
            o = m[m.method == 'OPT'].iloc[0]; g = m[m.method == 'Always GPT-4'].iloc[0]
            op_rows.append({'population': name, 'seed': seed, 'chosen_lambda': lam, 'opt_quality': o.quality,
                            'gpt4_quality': g.quality, 'quality_change': o.quality - g.quality,
                            'opt_cost_per_1000_usd': o.cost_per_1000_usd, 'gpt4_cost_per_1000_usd': g.cost_per_1000_usd,
                            'cost_saving_pct': 100 * (1 - o.cost_per_1000_usd / g.cost_per_1000_usd),
                            'task_balanced_cost_saving_pct': 100 * (1 - o.task_balanced_cost_per_1000_usd / g.task_balanced_cost_per_1000_usd),
                            'task_balanced_quality_change': o.task_balanced_quality - g.task_balanced_quality,
                            'share_GPT-4': o['share_GPT-4']})
            for l in LAMBDAS:
                pl = dd['per_lambda'][l]
                rules.append(f"## {name} | seed {seed} | lambda {l} | min leaf {pl['opt_frac']:.1%} of train"
                             + (' | OPERATING POINT' if l == lam else '') + '\n' + tree_rules(pl['opt']))
    pd.DataFrame(op_rows).to_csv(OUT / 'operating_points.csv', index=False)
    (OUT / 'learned_trees.txt').write_text('\n'.join(rules))

    # task-level results at the primary operating point (V1 split)
    d0 = det['v1']; lam0 = d0['operating_lambda']; te = d0['te']
    trows = []
    for meth in ['OPT', 'Always GPT-4', 'Always GPT-3.5', 'Regress-and-compare']:
        a = d0['per_lambda'][lam0]['pol'][meth]; qq, cc = outcome(te['q'], te['c'], a)
        df = pd.DataFrame({'family': te['family'], 'q': qq, 'c': cc, 'g4': a == 2})
        for fam, g in df.groupby('family'):
            trows.append({'lambda': lam0, 'method': meth, 'family': fam, 'n': len(g), 'quality': g.q.mean(),
                          'cost_per_1000_usd': 1000 * g.c.mean(), 'share_GPT-4': g.g4.mean()})
    pd.DataFrame(trows).to_csv(OUT / 'family_metrics_operating_point.csv', index=False)

    # ---- robustness ----
    rob_l = [0.05, 0.1, 0.2, 0.4]
    lofo = leave_one_family_out(primary, rob_l); lofo.to_csv(OUT / 'leave_one_family_out.csv', index=False)
    abl = ablations(primary, SEEDS, rob_l); abl.to_csv(OUT / 'feature_ablations.csv', index=False)
    cr = cost_ratio_sensitivity(primary, rob_l); cr.to_csv(OUT / 'cost_ratio_sensitivity.csv', index=False)
    gg = global_vs_greedy(primary, rob_l); gg.to_csv(OUT / 'global_vs_greedy.csv', index=False)

    # min-leaf sensitivity (V1 split, primary)
    d0 = det['v1']; tr, va, te = d0['tr'], d0['va'], d0['te']; ref = d0['ref']
    ml_rows = []
    for lam in rob_l:
        rtr, rva, rte = (rewards(d['q'], d['c'], lam, ref) for d in (tr, va, te))
        for frac in LEAF_FRACS:
            tree = fit_tree(tr['x'], rtr, d0['cand'], 2, int(np.ceil(frac * len(tr['x']))))
            av, at = predict(tree, va['x']), predict(tree, te['x'])
            ml_rows.append({'lambda': lam, 'min_leaf_frac': frac, 'leaves': tree['leaves'],
                            'val_reward': rva[np.arange(len(av)), av].mean(),
                            'test_reward': rte[np.arange(len(at)), at].mean()})
    pd.DataFrame(ml_rows).to_csv(OUT / 'min_leaf_sensitivity.csv', index=False)

    (OUT / 'run_record.json').write_text(json.dumps({
        'lambdas': LAMBDAS, 'leaf_fracs': LEAF_FRACS, 'seeds': [str(s) for s in SEEDS],
        'quality_tolerance_for_operating_point': QUALITY_TOLERANCE,
        'bootstrap': {'reps': BOOT_REPS, 'seed': BOOT_SEED, 'scheme': 'paired, prompt-level, stratified by task'},
        'runtime_seconds': time.perf_counter() - t_start}, indent=2) + '\n')
    from .v1_benchmark import v1_saving_by_family
    v1_saving_by_family()
    from .figures import make_all
    make_all()
    print('done in', round(time.perf_counter() - t_start, 1), 's')


def bootstrap_with_mixture(det, comps, lambdas, name):
    """Random mixture is an analytic expectation; add it as pseudo-actions via expected outcome."""
    plain = [c for c in comps if c != 'Random mixture']
    out = bootstrap(det, plain, lambdas, name)
    te, ref = det['te'], det['ref']
    tasks = te['tasks']; groups = [np.flatnonzero(tasks == t) for t in sorted(set(tasks))]
    rng = np.random.default_rng(BOOT_SEED + 1)
    idx_list = [np.concatenate([rng.choice(g, len(g), replace=True) for g in groups]) for _ in range(BOOT_REPS)]
    extra = []
    for lam in lambdas:
        pl = det['per_lambda'][lam]
        w = np.bincount(predict(pl['opt'], det['va']['x']), minlength=3) / len(det['va']['x'])
        qo, co = outcome(te['q'], te['c'], pl['pol']['OPT'])
        qb, cb = te['q'] @ w, te['c'] @ w
        d = (qo - lam * co / ref) - (qb - lam * cb / ref)
        boot = np.array([d[i].mean() for i in idx_list]); lo, hi = np.quantile(boot, [.025, .975])
        extra.append({'population': name, 'lambda': lam, 'comparison': 'OPT minus Random mixture',
                      'metric': 'reward', 'mean_difference': d.mean(), 'ci95_low': lo, 'ci95_high': hi})
    return pd.concat([out, pd.DataFrame(extra)], ignore_index=True)


if __name__ == '__main__':
    main()
