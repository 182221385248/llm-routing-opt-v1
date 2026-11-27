import unittest
import numpy as np
from router_v2.data import allocate, family, load_pool
from router_v2.methods import candidates, LabelTree, RegressCompare, rewards, outcome
from router_v2.run import select_tree


class RouterV2Tests(unittest.TestCase):
    def test_allocation_is_task_stratified_and_disjoint(self):
        tasks = np.array(['a'] * 100 + ['b'] * 50 + ['c'] * 3)
        s = allocate(tasks, 7)
        self.assertEqual(set(s), {'train', 'validation', 'test'})
        for t in 'abc':
            m = tasks == t
            self.assertTrue(all((s[m] == k).any() for k in ['train', 'validation', 'test']))
        self.assertEqual(((s == 'train') & (tasks == 'a')).sum(), 60)
        self.assertTrue(np.array_equal(s, allocate(tasks, 7)))

    def test_family_mapping(self):
        self.assertEqual(family('mmlu-anatomy'), 'MMLU')
        self.assertEqual(family('grade-school-math'), 'GSM8K')
        self.assertEqual(family('chinese_poem'), 'Other')

    def test_candidates_handle_indicators_and_quantiles(self):
        x = np.column_stack([np.arange(100.), np.zeros(100), np.r_[np.zeros(50), np.ones(50)]])
        c = candidates(x, [0, 1, 2])
        self.assertIn((2, 0.5), c)
        self.assertFalse(any(j == 1 for j, _ in c))      # constant column gives no split
        self.assertEqual(len([1 for j, _ in c if j == 0]), 3)

    def test_validation_selects_leaf_size_without_test_data(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(400, 1)); r = np.column_stack([x[:, 0] > 0, x[:, 0] <= 0]).astype(float)
        v, tree, frac, _ = select_tree(x[:300], r[:300], x[300:], r[300:], [(0, 0.0)], 2)
        self.assertGreater(v, 0.95)
        self.assertEqual(tree['leaves'], 2)

    def test_regress_and_compare_and_label_tree_shapes(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(300, 2)); q = rng.integers(0, 2, size=(300, 3)).astype(float)
        c = np.abs(rng.normal(size=(300, 3))) + .1
        a = RegressCompare([0, 1]).fit(x, q, c).route(x, .1, c[:, 2].mean())
        self.assertEqual(a.shape, (300,)); self.assertTrue(set(a) <= {0, 1, 2})
        b = LabelTree([0, 1], 2, 10).fit(x, rewards(q, c, .1, 1)).route(x)
        self.assertTrue(set(b) <= {0, 1, 2})
        qq, cc = outcome(q, c, a)
        self.assertTrue(np.allclose(qq, q[np.arange(300), a]))

    def test_primary_population_is_binary(self):
        p = load_pool()
        q = p['q'][p['binary']]
        self.assertTrue(((q == 0) | (q == 1)).all())
        self.assertEqual(len(p['x']), 36481)


if __name__ == '__main__':
    unittest.main()
