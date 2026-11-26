"""Small regression cases for the details that change model outputs or rankings."""
import unittest

import numpy as np
import torch

from classifiers import HybridPooling, make_cnn
from ranking import edge_costs, evaluate, rank_period, root_tree, tree_betweenness


class ReferenceTests(unittest.TestCase):
    def test_hybrid_pooling(self):
        x = torch.tensor([[[2., 8., 4.]]])
        pool = HybridPooling()
        torch.testing.assert_close(pool(x), torch.tensor([[[6.5, 3.]]]))
        pool(x).sum().backward()
        self.assertEqual(pool.p.grad.item(), -5.)
        with torch.no_grad():
            pool.p.fill_(2.)
        torch.testing.assert_close(pool(x), torch.tensor([[[2., 0.]]]))
        model = make_cnn()
        self.assertEqual(len({id(m.p) for m in model if isinstance(m, HybridPooling)}), 3)
        self.assertEqual(tuple(model(torch.zeros(2, 1, 300)).shape), (2, 2))

    def test_target_denominators_and_reciprocal_edges(self):
        # Target 1 receives three reposts (one a self-loop) and one reply.
        tx = np.array([[2, 1, 1, 1, 1], [2, 1, 1, 1, 1], [1, 1, 1, 1, 1],
                       [3, 1, 1, 1, 2], [1, 2, 1, 1, 2]])
        pairs, costs = edge_costs(tx, 3)
        np.testing.assert_array_equal(pairs, [[1, 1], [1, 2], [1, 3], [2, 1]])
        np.testing.assert_allclose(costs, 1 / (np.array([1/6, 1/3, 1/2, 1/2]) + 1e-9))

    def test_root_component_equal_costs_and_score_ties(self):
        # A tied triangle, a separate edge and an isolate. User 1 wins the
        # triangle's endpoint tie. All other users have zero betweenness.
        pairs = np.array([[2, 3], [1, 3], [1, 2], [4, 5]])
        parent, order = root_tree(pairs, np.ones(4), 6)
        self.assertEqual(order, [0, 1, 2])
        np.testing.assert_array_equal(tree_betweenness(parent, order), [1, 0, 0, 0, 0, 0])

    def test_path_filtering_and_empty_fallback(self):
        # Authentic message 1 would wrongly connect both ends of the rumor path.
        tx = np.array([[2, 1, 2, 1, 1], [3, 2, 2, 1, 1], [4, 3, 2, 2, 2], [4, 1, 1, 1, 1]])
        args = (tx, np.array([0, 1]), 4)
        first, _, _ = rank_period(*args, 1, np.random.default_rng(42))
        second, scores, _ = rank_period(*args, 2, np.random.default_rng(42))
        np.testing.assert_array_equal(first, [2, 1, 3, 4])
        np.testing.assert_array_equal(second, [2, 3, 1, 4])
        np.testing.assert_array_equal(scores, [0, 2, 2, 0])
        empty, _, stats = rank_period(tx, np.zeros(2, dtype=int), 4, 3, np.random.default_rng(42))
        self.assertTrue(stats["random_fallback"])
        np.testing.assert_array_equal(np.sort(empty), np.arange(1, 5))

    def test_standard_and_released_recall(self):
        ids = np.arange(1, 301)
        result = list(evaluate(ids, ids))
        self.assertEqual(result[0]["recall"], 50/300)
        self.assertEqual(result[0]["precision"], 1)
        self.assertEqual(result[0]["f1"], 100/350)
        self.assertEqual(result[-1]["released_recall"], 6)
        self.assertEqual(result[-1]["f1"], 1)


if __name__ == "__main__":
    unittest.main()
