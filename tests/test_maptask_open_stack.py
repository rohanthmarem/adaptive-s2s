import unittest

import numpy as np

from scripts.maptask_open_stack import act, choose, loss, probs


class StackTests(unittest.TestCase):
    def test_multiclass_gradient_and_posterior(self):
        rng = np.random.default_rng(63)
        x = rng.normal(size=(50, 5))
        y = rng.integers(0, 3, size=50)
        w = rng.normal(size=10)
        v = rng.normal(size=10)
        _, g = loss(w, x, y, 2, 2.0)
        hi = loss(w + 1e-5 * v, x, y, 2, 2.0)[0]
        lo = loss(w - 1e-5 * v, x, y, 2, 2.0)[0]
        self.assertAlmostEqual((hi - lo) / 2e-5, g @ v, places=6)
        np.testing.assert_allclose(probs(x @ w.reshape(5, 2)).sum(1), 1.0)

    def test_primary_decision_has_no_membership_dependence(self):
        rng = np.random.default_rng(80)
        n = 540
        p = probs(rng.normal(size=(n, 2)))
        y = np.arange(n) % 3
        paired = np.array([[1, 4, 7], [0, 3, 6]])
        instruction = (np.arange(n) % 9) == 2
        a = rng.uniform(size=(n, 2))
        b = 1 - a
        rule = choose(p, a, y, paired, instruction, 0.04, False)
        self.assertEqual(rule, choose(p, b, y, paired, instruction, 0.04, False))
        self.assertEqual(rule["membership"], 0)
        calls = act(p, a, rule)
        np.testing.assert_array_equal(calls, act(p, b, rule))
        for group in (y != 1, y == 2, instruction):
            self.assertLessEqual(np.mean(calls[group] == 1), 0.04)
        self.assertLessEqual(np.mean(calls[y == 2] == 0), 0.09)
