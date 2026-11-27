"""Baseline routers for V3, including two used in practice, with their own cost counted.

Router cost (USD per prompt) is added to the cost of the LLM calls it makes:
  * prompt-feature tree (length, format flags): 0 (regular expressions)
  * anything that embeds the prompt: prompt tokens x EMBED_PRICE
  * FrugalGPT scorer: (prompt + response tokens) x EMBED_PRICE per response scored
EMBED_PRICE is the historical OpenAI ada-002 embedding price ($0.10 per 1M tokens), matching the
benchmark's 2023 price era; LLM_ROUTER_PRICE ($0.20 per 1M input tokens, a 7B-class model) is used
in a sensitivity row for a RouteLLM-style router that is itself a small LLM.
"""
import itertools
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

EMBED_PRICE = 0.10e-6
LLM_ROUTER_PRICE = 0.20e-6


def embed_cost(tokens):
    return tokens * EMBED_PRICE


class RegressCompare:
    """HAIM-style: pretrained-embedding components + prompt features -> gradient boosting
    predicting each model's score and cost; route to the highest predicted reward."""

    def __init__(self, seed=0):
        self.seed = seed

    def _m(self):
        return HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05,
                                             min_samples_leaf=50, random_state=self.seed)

    def fit(self, F, q, c):
        self.qm = [self._m().fit(F, q[:, m]) for m in range(q.shape[1])]
        self.cm = [self._m().fit(F, c[:, m]) for m in range(c.shape[1])]
        return self

    def route(self, F, lam, ref):
        qh = np.column_stack([m.predict(F) for m in self.qm])
        ch = np.column_stack([np.maximum(m.predict(F), 0) for m in self.cm])
        return (qh - lam * ch / ref).argmax(1)


class LabelTree:
    def __init__(self, depth, min_leaf):
        self.clf = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=min_leaf, random_state=0)

    def fit(self, F, r):
        self.clf.fit(F, r.argmax(1)); return self

    def route(self, F):
        return self.clf.predict(F).astype(int)


class RouteLLM:
    """RouteLLM-style strong/weak router: a classifier on the frozen prompt embedding predicts
    P(weak model is at least as good as the strong one); send to weak when P >= tau.
    tau is chosen on validation for each lambda."""

    def __init__(self, weak, strong):
        self.weak, self.strong = weak, strong

    def fit(self, E, q):
        y = (q[:, self.weak] >= q[:, self.strong]).astype(int)
        self.sc = StandardScaler().fit(E)
        self.clf = LogisticRegression(C=0.5, max_iter=2000).fit(self.sc.transform(E), y)
        return self

    def prob(self, E):
        return self.clf.predict_proba(self.sc.transform(E))[:, 1]

    def route(self, p, tau):
        return np.where(p >= tau, self.weak, self.strong)


class Cascade:
    """FrugalGPT-style cascade: call models in increasing cost order; after each call a learned
    scorer estimates P(answer correct) from the prompt and the response (response length and
    whether it agrees with the previous model's answer); stop when P >= that stage's threshold.
    Scorers are trained on training data; the chain and thresholds are chosen on validation."""

    def __init__(self, frontier, seed=0):
        self.frontier, self.seed = list(frontier), seed

    def _feat(self, P, rlen, ah, m, prev):
        cols = [P, np.log1p(np.maximum(rlen[:, m], 0))[:, None]]
        cols.append((ah[:, m] == ah[:, prev]).astype(float)[:, None] if prev is not None else np.zeros((len(P), 1)))
        return np.hstack(cols)

    def fit(self, P, rlen, ah, q):
        self.scorers = {}
        for m in self.frontier:
            for prev in [None] + [o for o in self.frontier if o != m]:
                y = (q[:, m] == 1).astype(int)
                if y.min() == y.max():
                    self.scorers[(m, prev)] = float(y.mean()); continue
                clf = HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.05,
                                                     min_samples_leaf=50, random_state=self.seed)
                self.scorers[(m, prev)] = clf.fit(self._feat(P, rlen, ah, m, prev), y)
        return self

    def probs(self, P, rlen, ah, chain):
        out, prev = [], None
        for m in chain[:-1]:
            s = self.scorers[(m, prev)]
            out.append(np.full(len(P), s) if isinstance(s, float) else s.predict_proba(self._feat(P, rlen, ah, m, prev))[:, 1])
            prev = m
        return out

    @staticmethod
    def run(chain, probs, taus, q, c, rlen, tokens):
        """Return (score, LLM cost + scorer cost, final model) per prompt."""
        n = len(q)
        done = np.zeros(n, bool); final = np.full(n, chain[-1]); cost = np.zeros(n)
        for stage, m in enumerate(chain):
            active = ~done
            cost[active] += c[active, m]
            if stage < len(chain) - 1:
                cost[active] += (tokens[active] + np.maximum(rlen[active, m], 0) / 4) * EMBED_PRICE
                acc = active & (probs[stage] >= taus[stage])
                final[acc] = m; done |= acc
        return q[np.arange(n), final], cost, final

    def chains(self):
        f = self.frontier
        out = [list(ch) for L in (2, 3) for ch in itertools.combinations(f, L)]
        return out
