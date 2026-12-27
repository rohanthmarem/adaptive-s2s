import unittest

import numpy as np

from scripts import v6_prosem_metrics as metrics
from scripts import v6_prosem_qwen_report as study


class Reports(unittest.TestCase):
    def setUp(self):
        self.panel = metrics.Panel(
            np.array([1, 2, 6, 0, 4, 5, 3]),
            np.array(["one"] * 3 + ["two"] * 2 + ["three"] * 2),
            np.array([5, 5, 5, 6, 6, 7, 7]),
            np.array([8, 8, 12, 20, 24, 8, 8]),
        )
        self.scores = np.eye(7, dtype="f")[self.panel.y]
        self.top = np.arange(32, 39, dtype=np.int64)[self.panel.y]

    def test_source_dev_ties_prefer_earliest(self):
        table = np.stack([-self.scores, self.scores, self.scores, -self.scores])
        metrics_by_epoch = [[0, 0], [1, 1], [1, 1], [0, 0]]
        validation = study.development(self.panel, table)
        self.assertEqual(validation["epoch"], 2)
        np.testing.assert_allclose(np.array(validation["validation"])[:, 1], np.array(metrics_by_epoch)[:, 1])

    def test_unconstrained_greedy_does_not_promote_random_other_tokens(self):
        full = study.native(self.panel, self.scores, self.top)
        self.assertEqual(full["both"], len(self.panel.i))
        self.top[0] = 888
        result = study.native(self.panel, self.scores, self.top)
        self.assertEqual(result["format"], 6)
        self.assertEqual(result["both"], len(self.panel.i) - 2)
        self.assertEqual(result["hits"], 6)
        self.top[0] = 34
        with self.assertRaises(ValueError):
            study.native(self.panel, self.scores, self.top)

    def test_reverse_prompt_and_abstention(self):
        tokens = np.array([[33, 32], [32, 33]] + [[188, 83]] * 5)
        values = np.stack((tokens == 32, tokens == 33), axis=-1).astype("f")
        result = study.choices(self.panel, values, tokens)
        self.assertEqual(result["pairs"], 1)
        self.assertEqual(result["both_orders_correct"], 1)
        self.assertEqual(result["free_both_orders_correct"], 1)
        tokens[0, 1] = 5
        result = study.choices(self.panel, values, tokens)
        self.assertEqual(result["both_orders_correct"], 1)
        self.assertEqual(result["free_both_orders_correct"], 0)

    def test_zero_duplicates_must_match(self):
        study.invariant(self.panel, np.zeros_like(self.scores))
        with self.assertRaises(ValueError):
            study.invariant(self.panel, self.scores)
