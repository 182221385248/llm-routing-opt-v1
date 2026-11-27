import unittest
import numpy as np
from router_v1.core import fit_tree
from router_v3.tree import Prepared, fit, predict
from router_v3.impute import mask_mcar, mean_impute, opt_knn, svd_impute
from router_v3.routers import Cascade, EMBED_PRICE
from router_v3.data import pareto_models
from router_v3.run import uses_embedding


class RouterV3Tests(unittest.TestCase):
    def test_all_threshold_search_matches_brute_force(self):
        rng = np.random.default_rng(3)
        for _ in range(8):
            n = 60
            x = np.column_stack([rng.integers(0, 12, n), rng.normal(size=n).round(1), rng.integers(0, 2, n)]).astype(float)
            r = rng.normal(size=(n, 4))
            cand = [(j, float(t)) for j in range(3) for t in (lambda u: (u[:-1] + u[1:]) / 2)(np.unique(x[:, j]))]
            for ml in (1, 5, 9):
                a = fit(Prepared(x), r, [ml])[ml]
                self.assertAlmostEqual(a['score'], fit_tree(x, r, cand, 2, ml)['score'], places=8)
                self.assertAlmostEqual(r[np.arange(n), predict(a, x)].sum(), a['score'], places=8)
                g = fit(Prepared(x), r, [ml], greedy=True)[ml]
                self.assertAlmostEqual(g['score'], fit_tree(x, r, cand, 2, ml, greedy=True)['score'], places=8)

    def test_one_pass_matches_separate_leaf_sizes(self):
        rng = np.random.default_rng(5)
        x = rng.normal(size=(200, 3)); r = rng.normal(size=(200, 3))
        both = fit(Prepared(x), r, [5, 20])
        self.assertAlmostEqual(both[5]['score'], fit(Prepared(x), r, [5])[5]['score'])
        self.assertAlmostEqual(both[20]['score'], fit(Prepared(x), r, [20])[20]['score'])

    def test_imputation_keeps_observed_cells_and_beats_noise(self):
        rng = np.random.default_rng(0)
        latent = rng.normal(size=400)
        S = (latent[:, None] + 0.5 * rng.normal(size=(400, 4)) > 0).astype(float)
        side = np.column_stack([latent + 0.3 * rng.normal(size=400), rng.normal(size=400)])
        obs = mask_mcar(S.shape, 0.4, 1)
        self.assertTrue(obs.any(1).all())
        W, trace = opt_knn(S, obs, side, k=8, iters=5)
        self.assertTrue(np.allclose(W[obs], S[obs]))
        self.assertLess(np.abs(W[~obs] - S[~obs]).mean(), np.abs(mean_impute(S, obs)[~obs] - S[~obs]).mean())
        V = svd_impute(S, obs, side)
        self.assertTrue(np.allclose(V[obs], S[obs]))

    def test_cascade_accounting(self):
        q = np.array([[1., 1.], [0., 1.]]); c = np.array([[1., 10.], [1., 10.]])
        rlen = np.zeros((2, 2), int); tokens = np.zeros(2)
        qq, cc, final = Cascade.run([0, 1], [np.array([.9, .1])], [.5], q, c, rlen, tokens)
        self.assertEqual(final.tolist(), [0, 1])
        self.assertEqual(qq.tolist(), [1., 1.])
        self.assertTrue(np.allclose(cc, [1., 11.]))

    def test_pareto_and_embedding_flag(self):
        q = np.array([[.5, .9, .4]]); c = np.array([[1., 5., 2.]])
        self.assertEqual(pareto_models(q, c), [0, 1])
        self.assertFalse(uses_embedding({'model': 0}))
        self.assertTrue(uses_embedding({'feature': 5, 'threshold': 0, 'left': {'model': 0}, 'right': {'model': 1}}))


if __name__ == '__main__':
    unittest.main()
