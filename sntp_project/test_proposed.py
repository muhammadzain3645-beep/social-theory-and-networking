"""Regression checks for entropy degeneracies and the independent SIR experiment."""
import unittest

import networkx as nx
import numpy as np

from proposed_experiment import entropy, simulate


class ProposedTests(unittest.TestCase):
    def test_constant_and_zero_indicators(self):
        normalized, values, weights = entropy(np.array([[1., 0., 0.], [1., 0., 1.], [1., 0., 2.]]))
        self.assertTrue(np.isfinite(values).all())
        np.testing.assert_array_equal(weights[:2], 0)
        self.assertAlmostEqual(weights[2], 1.)
        np.testing.assert_array_equal(normalized[:, 2], [0., .5, 1.])
        self.assertTrue(np.isfinite(entropy(np.ones((3, 2)))[2]).all())
        np.testing.assert_array_equal(entropy(np.ones((3, 2)))[2], 0)

    def test_common_sir_trials(self):
        graph = nx.DiGraph()
        graph.add_nodes_from(range(1, 61))
        graph.add_weighted_edges_from((i, i + 1, 2.) for i in range(1, 60))
        order = np.arange(1, 61)
        results = simulate(graph, {"a": order, "b": order}, 42, 3)
        self.assertEqual([r["infected"] for r in results if r["method"] == "a"],
                         [r["infected"] for r in results if r["method"] == "b"])
        self.assertEqual(results, simulate(graph, {"a": order, "b": order}, 42, 3))


if __name__ == "__main__":
    unittest.main()
