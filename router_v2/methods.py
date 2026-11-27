"""Routing policies for V2. The exact/greedy tree search is reused unchanged from V1."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.tree import DecisionTreeClassifier
from router_v1.core import fit_tree, predict

__all__ = ['candidates', 'fit_tree', 'predict', 'RegressCompare', 'LabelTree', 'rewards', 'outcome']


def rewards(q, c, lam, ref):
    return q - lam * c / ref


def outcome(q, c, actions):
    i = np.arange(len(actions))
    return q[i, actions], c[i, actions]


def candidates(x, features, levels=(0.25, 0.5, 0.75)):
    """Training-set quantile thresholds for continuous features, 0.5 for indicators."""
    out = []
    for j in features:
        col = x[:, j]
        if set(np.unique(col)) <= {0.0, 1.0}:
            if len(np.unique(col)) > 1:
                out.append((j, 0.5))
            continue
        for t in np.unique(np.quantile(col, levels)):
            if (col <= t).any() and (col > t).any():
                out.append((j, float(t)))
    return out


class RegressCompare:
    """Predict each model's quality and cost from prompt features, route to the highest
    predicted reward. Fixed, untuned hyperparameters (no test information)."""

    def __init__(self, features, seed=0):
        self.features = list(features)
        self.seed = seed

    def _model(self):
        return HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05,
                                             min_samples_leaf=50, random_state=self.seed)

    def fit(self, x, q, c):
        xf = x[:, self.features]
        self.qm = [self._model().fit(xf, q[:, m]) for m in range(q.shape[1])]
        self.cm = [self._model().fit(xf, c[:, m]) for m in range(c.shape[1])]
        return self

    def predicted(self, x):
        xf = x[:, self.features]
        qh = np.column_stack([m.predict(xf) for m in self.qm])
        ch = np.column_stack([np.maximum(m.predict(xf), 0) for m in self.cm])
        return qh, ch

    def route(self, x, lam, ref):
        qh, ch = self.predicted(x)
        return (qh - lam * ch / ref).argmax(axis=1)


class LabelTree:
    """'Predict the best model' baseline: a depth-limited CART classifier trained on the
    per-prompt oracle label (ties go to the cheapest model). Ignores how much is lost
    by each wrong assignment, which is exactly what the policy-tree objective adds."""

    def __init__(self, features, depth, min_leaf, seed=0):
        self.features = list(features)
        self.clf = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=min_leaf, random_state=seed)

    def fit(self, x, r):
        self.clf.fit(x[:, self.features], r.argmax(axis=1))
        return self

    def route(self, x):
        return self.clf.predict(x[:, self.features]).astype(int)
