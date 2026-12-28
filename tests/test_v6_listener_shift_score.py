import unittest

import numpy as np
from scipy.special import softmax

from scripts import v6_listener_shift_score as scoring


class CalibrationScoring(unittest.TestCase):
    def setUp(self):
        self.actors = np.array([0, 1, 1, 0, 0])
        self.x = np.array([[4, 1], [3, 0], [3, 4], [3, 2], [4, 0]], dtype=float)
        self.x = np.pad(self.x, ((0, 0), (0, 5)), constant_values=-4.0)
        self.votes = np.eye(7)[[0, 0, 1, 1, 0]]
        self.votes[-1, :2] = 0.5
        self.pairs = np.array([[0, 3, 0, 1], [1, 2, 0, 1]])

    def test_matches_direct_probabilities_and_offsets_never_change_order(self):
        offsets = {key: np.zeros((2, 3, 7)) for key in scoring.CODES}
        offsets["n64"][0, 1:, 1] = 2
        groups = scoring.panel(self.actors, self.votes, self.pairs)
        stats = scoring.blocks(self.x, groups, offsets)
        idx = scoring.CODES.index("n64")
        np.testing.assert_array_equal(stats["pair_direction"], 1)
        np.testing.assert_array_equal(stats["pair_both"][0, idx], [0, 1, 1])
        np.testing.assert_array_equal(stats["pair_both"][1, idx], [1, 1, 1])
        np.testing.assert_array_equal(stats["majority_accuracy"][0, idx], [0.5, 1, 1])
        np.testing.assert_array_equal(stats["majority_uar"][0, idx], [0.5, 1, 1])
        expected = 0.0
        for i in [0, 3, 4]:
            probs = softmax(self.x[i] + offsets["n64"][0, 1])
            expected -= sum(self.votes[i] * np.log(probs)) / 3
        self.assertAlmostEqual(stats["listener_ce"][0, idx, 1], expected)
        self.assertAlmostEqual(scoring.summary(stats)["n64"]["pair_both"], 5 / 6)

    def test_rejects_bad_votes_pairs_labels_and_cross_actor(self):
        for pair in [
            [0, 2, 0, 1],
            [0, 4, 0, 1],
            [0, 3, 1, 0],
            [0, -2, 0, 1],
            [0, 5, 0, 1],
            [0, 0, 0, 0],
        ]:
            with self.assertRaises(ValueError):
                scoring.panel(self.actors, self.votes, np.asarray([pair, self.pairs[1]]))
        with self.assertRaises(ValueError):
            scoring.panel(self.actors, self.votes * 2, self.pairs)
        with self.assertRaises(ValueError):
            scoring.panel(self.actors, self.votes, self.pairs[:1])

    def test_cluster_resampling_and_per_draw_contrasts(self):
        x = np.array([[1, 5], [2, 8]], float)
        weight = np.array([[1, 0], [0.5, 0.5], [0, 1]])
        summary, boot, draw = scoring.estimate(x, weight)
        np.testing.assert_array_equal(boot, [3, 4, 5])
        np.testing.assert_array_equal(draw, [1.5, 6.5])
        self.assertEqual(summary["delta"], 4)
        np.testing.assert_allclose(summary["interval"], [3.05, 4.95])
        with self.assertRaises(ValueError):
            scoring.diff(x, x[0])

    def test_equal_languages_and_paired_indices(self):
        table = {}
        weights = {}
        for name, n, delta in [("subesco", 20, -0.03), ("mcae", 6, -0.01)]:
            a = np.zeros((n, len(scoring.CODES), 4))
            a[:, scoring.CODES.index("n64")] = delta
            table[name] = {"a": {k: a for k in scoring.FOCUS}}
            weights[name] = np.full((20, n), 1 / n)
        result = scoring.contrast(table, "a", "n64", "a", "none", weights)
        self.assertAlmostEqual(result["equal_corpus"]["listener_ce"]["delta"], -0.02)
        self.assertFalse(scoring.criteria(result)["pass"])

    def test_gate_is_joint_and_promotion_stays_off(self):
        joint = {"listener_ce": {"delta": -0.02, "interval": [-0.05, -0.0001]}}
        scores = {
            d: {
                "listener_ce": {"delta": -0.02},
                "majority_accuracy": {"delta": -0.005},
                "pair_both": {"delta": -0.005},
            }
            for d in ["subesco", "mcae"]
        }
        base = {"equal_corpus": joint, "domains": scores}
        self.assertTrue(scoring.criteria(base)["pass"])
        self.assertFalse(scoring.criteria(base)["promotion"])
        for target, key, value in [
            (joint, "listener_ce", -0.019),
            (scores["mcae"], "listener_ce", 0.0),
            (scores["subesco"], "pair_both", -0.006),
            (scores["mcae"], "majority_accuracy", -0.006),
        ]:
            save = target[key]["delta"]
            target[key]["delta"] = value
            self.assertFalse(scoring.criteria(base)["pass"])
            target[key]["delta"] = save
        joint["listener_ce"]["interval"][1] = 0.0
        self.assertFalse(scoring.criteria(base)["pass"])
