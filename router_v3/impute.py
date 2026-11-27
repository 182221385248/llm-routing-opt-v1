"""Missing-score imputation (Lecture 20): mean, opt.knn (coordinate descent), and SVD imputation.

Setting: in practice a router's training set is not evaluated on every model. We hide a share
of training cells completely at random, impute them from the observed cells plus prompt
embeddings, train the router on the completed reward matrix, and evaluate on test prompts with
observed scores only.
"""
import numpy as np
from scipy import sparse
from sklearn.neighbors import NearestNeighbors


def mask_mcar(shape, rate, seed):
    """True = observed. Every row keeps at least one observed model."""
    rng = np.random.default_rng(seed)
    obs = rng.random(shape) >= rate
    empty = ~obs.any(axis=1)
    obs[np.flatnonzero(empty), rng.integers(0, shape[1], empty.sum())] = True
    return obs


def mean_impute(S, obs):
    W = S.copy()
    col = np.array([S[obs[:, j], j].mean() for j in range(S.shape[1])])
    W[~obs] = np.take(col, np.nonzero(~obs)[1])
    return W


def opt_knn(S, obs, side, k=10, iters=8, side_weight=1.0, tol=1e-4):
    """opt.knn from Lecture 20, solved by coordinate descent.

    Minimises sum_{i in I} sum_j z_ij ||w_i - w_j||^2 over the missing entries w (and the
    neighbour indicators z), where rows are [side features | scores]. Alternates: (1) z = each
    incomplete row's k nearest neighbours under the current imputation; (2) closed-form update
    of every missing entry: w_id = (sum_j z_ij x_jd + sum_{j in I} z_ji x_jd) / (k + sum_{j in I} z_ji).
    Returns imputed scores and the objective trace.
    """
    n, p = S.shape
    W = mean_impute(S, obs)
    sd = side / (side.std(axis=0) + 1e-9) * side_weight / np.sqrt(side.shape[1])
    inc = np.flatnonzero(~obs.all(axis=1))
    trace = []
    for _ in range(iters):
        full = np.hstack([sd, W])
        nn = NearestNeighbors(n_neighbors=k + 1).fit(full)
        dist, idx = nn.kneighbors(full[inc])
        idx = idx[:, 1:]; dist = dist[:, 1:]
        trace.append(float((dist ** 2).sum()))
        rows = np.repeat(inc, k)
        Z = sparse.csr_matrix((np.ones(rows.size), (rows, idx.ravel())), shape=(n, n))
        num = Z @ W + Z.T @ W
        den = np.zeros(n); den[inc] += k
        den += np.asarray(Z.sum(axis=0)).ravel()
        upd = num / np.maximum(den, 1e-9)[:, None]
        old = W[~obs].copy()
        W[~obs] = upd[~obs]
        if np.abs(W[~obs] - old).mean() < tol:
            break
    return np.clip(W, 0, 1), trace


def svd_impute(S, obs, side, rank=4, iters=50, tol=1e-5):
    """Iterative low-rank SVD imputation on [scores | standardized side features]."""
    sd = (side - side.mean(0)) / (side.std(0) + 1e-9)
    X = np.hstack([mean_impute(S, obs), sd])
    M = np.hstack([obs, np.ones_like(sd, dtype=bool)])
    mu = X.mean(0)
    for _ in range(iters):
        U, s, Vt = np.linalg.svd(X - mu, full_matrices=False)
        L = (U[:, :rank] * s[:rank]) @ Vt[:rank] + mu
        new = np.where(M, X, L)
        if np.abs(new - X).mean() < tol:
            X = new; break
        X = new
    return np.clip(X[:, :S.shape[1]], 0, 1)


def impute_cost(C, obs, tokens):
    """Unobserved model cost: per-model linear fit of cost on prompt tokens (observed rows only)."""
    out = C.copy()
    for j in range(C.shape[1]):
        o = obs[:, j]
        A = np.column_stack([np.ones(o.sum()), tokens[o]])
        beta, *_ = np.linalg.lstsq(A, C[o, j], rcond=None)
        out[~o, j] = np.maximum(beta[0] + beta[1] * tokens[~o], C[o, j].min())
    return out
