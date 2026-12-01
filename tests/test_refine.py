import unittest
import numpy as np
from router_v3.refine import imc, mask_column_sample, mask_task_block


class RefineTests(unittest.TestCase):
    def test_masks_hide_only_target_column(self):
        rng = np.random.default_rng(0)
        obs = mask_column_sample(1000, 5, 4, 0.2, rng)
        self.assertTrue(obs[:, :4].all())
        self.assertAlmostEqual(obs[:, 4].mean(), 0.2, delta=0.04)
        tasks = np.repeat(np.arange(10), 50)
        obs = mask_task_block(tasks, 5, 3, 0.5, rng)
        per_task = [obs[tasks == t, 3] for t in range(10)]
        self.assertTrue(all(p.all() or (~p).all() for p in per_task))
        self.assertEqual(sum(p.all() for p in per_task), 5)

    def test_low_rank_completion_with_side_information(self):
        rng = np.random.default_rng(1)
        n, k, d = 2000, 5, 6
        X = rng.standard_normal((n, d))
        S = np.clip(0.5 + 0.15 * (X @ rng.standard_normal((d, 1))) @ rng.standard_normal((1, k)), 0, 1)
        obs = rng.random((n, k)) > 0.4
        W = imc(S, obs, X, rank=1, lam_u=50.0)
        hid = ~obs
        self.assertTrue(np.allclose(W[obs], S[obs]))
        mean_err = np.abs(S[hid] - np.nanmean(np.where(obs, S, np.nan), 0)[np.nonzero(hid)[1]]).mean()
        self.assertLess(np.abs(W[hid] - S[hid]).mean(), 0.5 * mean_err)


if __name__ == '__main__':
    unittest.main()
