import unittest
from types import SimpleNamespace
import numpy as np
from router_v3.run import choose_leaf, _val_cost

class EmbeddingCostSelectionTests(unittest.TestCase):
    def test_surface_tree_can_win_after_actual_embedding_cost(self):
        x = np.zeros((2, 5)); x[:, 4] = [0, 1]
        trees = {20: {'model': 0}, 10: {'feature': 4, 'threshold': .5,
                 'left': {'model': 1}, 'right': {'model': 1}}}
        r = np.array([[.7, .71], [.7, .71]])
        value, leaf, tree = choose_leaf(trees, x, r, embedding_penalty=np.full(2, .03))
        self.assertEqual(leaf, 20)
        self.assertEqual(tree, {'model': 0})
        self.assertAlmostEqual(value, .7)

    def test_embedding_tree_can_still_win_when_gain_covers_cost(self):
        x = np.zeros((2, 5)); x[:, 4] = [0, 1]
        trees = {20: {'model': 0}, 10: {'feature': 4, 'threshold': .5,
                 'left': {'model': 1}, 'right': {'model': 1}}}
        r = np.array([[.7, .8], [.7, .8]])
        value, leaf, _ = choose_leaf(trees, x, r, embedding_penalty=np.full(2, .03))
        self.assertEqual(leaf, 10)
        self.assertAlmostEqual(value, .77)

    def test_operating_point_cost_uses_actual_policy_overhead(self):
        s = SimpleNamespace(va={'ca': np.array([[.1, .2], [.3, .4]]),
                                'emb_cost': np.array([.01, .02])})
        a = np.array([0, 1])
        self.assertAlmostEqual(_val_cost(s, a, np.zeros(2)), .25)
        self.assertAlmostEqual(_val_cost(s, a, s.va['emb_cost']), .265)
