"""Exact depth-<=2 policy-tree search over ALL thresholds at the second level.

The root split is searched over a fine grid (every 1% training quantile of each feature,
plus every value of a feature with <= 200 distinct values); each child's split is searched
over EVERY distinct threshold of every feature using prefix sums. The optimum is exact for
that class. With the default grid this matches what IAI's OptimalTreePolicyMaximizer searches
at depth 2 up to the root grid; run_root_grid_check() measures the effect of a finer root grid.

One pass evaluates several minimum-leaf sizes at once, so validation over leaf sizes is free.
"""
import numpy as np


class Prepared:
    """Per-feature sort orders and break positions, computed once per training set."""

    def __init__(self, x):
        self.x = np.asarray(x, dtype=np.float64)
        self.n, self.p = self.x.shape
        self.order = [np.argsort(self.x[:, j], kind='stable') for j in range(self.p)]
        self.sorted_vals = [self.x[o, j] for j, o in enumerate(self.order)]
        # break[i] = True when a threshold between sorted positions i and i+1 separates values
        self.brk = [np.r_[sv[1:] != sv[:-1], False] for sv in self.sorted_vals]


def _scan(P, total, cnt, m_tot, brk, sv, min_leaves, best, j):
    """Update best[k] with the best split of one feature given prefix sums P (n x K).
    cnt is non-decreasing, so each min-leaf constraint is an index interval."""
    # P has shape (K, n): actions x sorted rows (row-major over n is much faster to reduce)
    score = P.max(axis=0) + (total[:, None] - P).max(axis=0)
    score = np.where(brk, score, -np.inf)
    for k, ml in enumerate(min_leaves):
        a = int(np.searchsorted(cnt, ml, side='left'))           # first i with cnt >= ml
        b = int(np.searchsorted(cnt, m_tot - ml, side='right')) - 1  # last i with cnt <= m_tot - ml
        if a > b:
            continue
        i = a + int(score[a:b + 1].argmax())
        if score[i] > best[k][0] + 1e-9:
            t = 0.5 * (sv[i] + sv[i + 1])
            best[k] = (float(score[i]), j, float(t), int(P[:, i].argmax()), int((total - P[:, i]).argmax()))


def _best_stump_pair(prep, R_sorted, P_full, mask, min_leaves):
    """Best single split of the masked rows AND of their complement, for each min-leaf size.
    Uses prefix(complement) = prefix(all) - prefix(mask), so each feature costs one cumsum."""
    bestL = [(-np.inf, None, None, None, None) for _ in min_leaves]
    bestR = [(-np.inf, None, None, None, None) for _ in min_leaves]
    nL = int(mask.sum()); nR = prep.n - nL
    for j in range(prep.p):
        mo = mask[prep.order[j]]
        PL = np.cumsum(R_sorted[j] * mo[None, :], axis=1)
        cL = np.cumsum(mo)
        PR = P_full[j] - PL
        cR = np.arange(1, prep.n + 1) - cL
        if nL >= 2 * min(min_leaves):
            _scan(PL, PL[:, -1], cL, nL, prep.brk[j], prep.sorted_vals[j], min_leaves, bestL, j)
        if nR >= 2 * min(min_leaves):
            _scan(PR, PR[:, -1], cR, nR, prep.brk[j], prep.sorted_vals[j], min_leaves, bestR, j)
    return bestL, bestR


def _best_stump(prep, R_sorted, mask, min_leaves):
    best = [(-np.inf, None, None, None, None) for _ in min_leaves]
    m_tot = int(mask.sum())
    if m_tot < 2 * min(min_leaves):
        return best
    for j in range(prep.p):
        mo = mask[prep.order[j]]
        P = np.cumsum(R_sorted[j] * mo[None, :], axis=1)
        _scan(P, P[:, -1], np.cumsum(mo), m_tot, prep.brk[j], prep.sorted_vals[j], min_leaves, best, j)
    return best


def _leaf(R, mask):
    tot = R[mask].sum(axis=0)
    m = int(tot.argmax())
    return float(tot[m]), m


def root_candidates(prep, grid=np.linspace(0.01, 0.99, 99)):
    cands = []
    for j in range(prep.p):
        col = prep.x[:, j]
        u = np.unique(col)
        if len(u) <= 200:
            ts = (u[:-1] + u[1:]) / 2
        else:
            ts = np.unique(np.quantile(col, grid))
        cands.extend((j, float(t)) for t in ts if (col <= t).any() and (col > t).any())
    return cands


def fit(prep, R, min_leaves, depth=2, greedy=False, roots=None):
    """Return {min_leaf: tree} where a tree is a nested dict like V1's (model / feature, threshold)."""
    R = np.asarray(R, dtype=np.float64)
    R_sorted = [np.ascontiguousarray(R[o].T) for o in prep.order]   # each (K, n)
    full = np.ones(prep.n, dtype=bool)
    out = {}
    s0, m0 = _leaf(R, full)
    base = {ml: ({'model': m0, 'n': prep.n, 'depth': 0, 'leaves': 1}, s0) for ml in min_leaves}
    if depth == 0:
        return {ml: dict(t, score=s) for ml, (t, s) in base.items()}

    if greedy or depth == 1:
        stumps = _best_stump(prep, R_sorted, full, min_leaves)
        for k, ml in enumerate(min_leaves):
            s, j, t, lm, rm = stumps[k]
            tree, score = base[ml]
            if j is not None and s > score + 1e-9:
                col = prep.x[:, j]
                L, Rm = col <= t, col > t
                if depth == 1:
                    tree = _node(j, t, _mk_leaf(R, L), _mk_leaf(R, Rm)); score = s
                else:
                    left, sl = _grow_child(prep, R, R_sorted, L, ml)
                    right, sr = _grow_child(prep, R, R_sorted, Rm, ml)
                    tree = _node(j, t, left, right); score = sl + sr
            out[ml] = dict(tree, score=score)
        return out

    roots = roots if roots is not None else root_candidates(prep)
    P_full = [np.cumsum(Rs, axis=1) for Rs in R_sorted]
    best = {ml: base[ml] for ml in min_leaves}
    # depth-1 trees are included: a child may stay a leaf.
    for j, t in roots:
        col = prep.x[:, j]
        L = col <= t
        Rm = ~L
        nL, nR = int(L.sum()), int(Rm.sum())
        stL, stR = _best_stump_pair(prep, R_sorted, P_full, L, min_leaves)
        lsL, lmL = _leaf(R, L)
        lsR, lmR = _leaf(R, Rm)
        for k, ml in enumerate(min_leaves):
            if nL < ml or nR < ml:
                continue
            sl = max(lsL, stL[k][0]); sr = max(lsR, stR[k][0])
            if sl + sr > best[ml][1] + 1e-9:
                left = (_node(stL[k][1], stL[k][2], _leaf_dict(stL[k][3]), _leaf_dict(stL[k][4]))
                        if stL[k][0] > lsL + 1e-9 else _leaf_dict(lmL))
                right = (_node(stR[k][1], stR[k][2], _leaf_dict(stR[k][3]), _leaf_dict(stR[k][4]))
                         if stR[k][0] > lsR + 1e-9 else _leaf_dict(lmR))
                best[ml] = (_node(j, t, left, right), sl + sr)
    for ml, (tree, score) in best.items():
        out[ml] = dict(tree, score=score)
    return out


def _leaf_dict(m):
    return {'model': int(m), 'depth': 0, 'leaves': 1}


def _mk_leaf(R, mask):
    s, m = _leaf(R, mask)
    return {'model': m, 'n': int(mask.sum()), 'depth': 0, 'leaves': 1}


def _node(j, t, left, right):
    return {'feature': int(j), 'threshold': float(t), 'left': left, 'right': right,
            'depth': 1 + max(left['depth'], right['depth']), 'leaves': left['leaves'] + right['leaves']}


def _grow_child(prep, R, R_sorted, mask, ml):
    s_leaf, m_leaf = _leaf(R, mask)
    st = _best_stump(prep, R_sorted, mask, [ml])[0]
    if st[1] is not None and st[0] > s_leaf + 1e-9:
        return _node(st[1], st[2], _leaf_dict(st[3]), _leaf_dict(st[4])), st[0]
    return _leaf_dict(m_leaf), s_leaf


def predict(tree, x):
    x = np.asarray(x)
    out = np.empty(len(x), dtype=int)

    def go(node, ids):
        if 'model' in node:
            out[ids] = node['model']; return
        m = x[ids, node['feature']] <= node['threshold']
        go(node['left'], ids[m]); go(node['right'], ids[~m])
    go(tree, np.arange(len(x)))
    return out


def rules(tree, names, models, prefix=''):
    if 'model' in tree:
        return f'{prefix}-> {models[tree["model"]]}\n'
    s = f'{prefix}if {names[tree["feature"]]} <= {tree["threshold"]:.4g}:\n' + rules(tree['left'], names, models, prefix + '    ')
    return s + f'{prefix}else:\n' + rules(tree['right'], names, models, prefix + '    ')
