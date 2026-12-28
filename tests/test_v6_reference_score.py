import unittest

import numpy as np

from scripts import v6_reference_score as study


class ReferenceReadout(unittest.TestCase):
    def test_switches_use_only_last_observed_label(self):
        order = np.array([[[-1, -1], [0, -1], [0, 1], [1, 2], [2, 3]]])
        pop = study.metrics.depth.Population(
            np.zeros(5),
            np.zeros(5, dtype=int),
            np.eye(8)[[0, 1, 1, 1, 0]],
            np.array([True, True, True, False, True]),
            np.ones(5, bool),
        )
        masks = study.cases(order, pop)
        np.testing.assert_array_equal(masks["majority_switch"], [[0, 1, 0, 0, 0]])
        np.testing.assert_array_equal(masks["majority_stable"], [[0, 0, 1, 0, 0]])
        np.testing.assert_array_equal(masks["first"], [[1, 0, 0, 0, 0]])
        self.assertTrue(np.all(masks["first"] | masks["second_to_fifth"]))
        self.assertFalse(masks["sixth_or_later"].any())

    def test_salt_conditioned_metrics_keep_empty_rows_missing(self):
        selected = np.array([[1, 0, 0], [1, 1, 0]], bool)
        scores = np.array([[1.0, 0.5, 0.9], [0.0, 0.7, 0.6]])
        at = study.conditional(scores, selected)
        np.testing.assert_allclose(at, [0.5, 0.7, np.nan], equal_nan=True)
        with self.assertRaises(ValueError):
            study.conditional(scores, selected[0])

    def test_six_class_scores_and_unrestricted_diagnostic(self):
        raw = np.zeros((2, 8))
        raw[0, 6] = 9
        raw[0, 0] = 1
        pop = study.metrics.depth.Population(
            np.arange(2),
            np.zeros(2, dtype=int),
            np.array([np.eye(8)[0], np.zeros(8)]),
            np.array([True, False]),
            np.ones(2, bool),
        )
        scores = study.measure("cremad", pop, raw)
        self.assertEqual(scores["majority_accuracy"][0], 1)
        self.assertGreater(scores["eight_class_listener_ce"][0], 8)
        self.assertLess(scores["listener_ce"][0], 1.1)
        for x in scores.values():
            self.assertTrue(np.isnan(x[1]))

    def test_italian_uses_neutral_calm_union(self):
        z = np.zeros((2, 8))
        z[0, 6] = 7
        z[1, 7] = 6
        pop = study.metrics.depth.Population(
            np.arange(2), np.array([4, 6]), np.eye(7)[[4, 6]], np.ones(2, bool), np.ones(2, bool)
        )
        result = study.measure("italian", pop, z)
        np.testing.assert_array_equal(result["majority_accuracy"], [1, 1])
        self.assertLess(result["listener_ce"][0], 0.01)
        self.assertGreater(result["eight_class_listener_ce"][0], 7)
        self.assertLess(result["eight_class_listener_ce"][1], 0.02)

    def test_gate_fails_on_switch_or_null_control_or_repeat(self):
        delta = {
            c: {
                k: {
                    "listener_ce": {"delta": -0.04, "ci": [-0.06, -0.03]},
                    "majority_accuracy": {"delta": 0},
                    "switch_accuracy": {"delta": 0},
                }
                for k in [*study.DOMAINS, "equal_domain"]
            }
            for c in study.PLAN["contrasts"]
        }
        stress = {d: 0 for d in study.DOMAINS}
        self.assertTrue(all(study.gate(delta, stress).values()))
        delta["ordered.baseline"]["cremad"]["switch_accuracy"]["delta"] = -0.02
        self.assertFalse(all(study.gate(delta, stress).values()))
        delta["ordered.baseline"]["cremad"]["switch_accuracy"]["delta"] = 0
        delta["ordered.foreign"]["equal_domain"]["listener_ce"]["ci"] = [-0.03, 0.01]
        self.assertFalse(all(study.gate(delta, stress).values()))
        delta["ordered.foreign"]["equal_domain"]["listener_ce"]["ci"] = [-0.04, -0.02]
        stress["cremad"] = 0.031
        self.assertFalse(all(study.gate(delta, stress).values()))

    def test_no_preceding_turn_means_no_effect(self):
        histories = np.array([[[-1, -1], [0, -1]]])
        logits = np.zeros((5, 1, 2, 8))
        logits[1, :, 1, 0] = 4
        study.check_predictions(logits, histories)
        logits[2, :, 0, 1] = 0.2
        with self.assertRaises(ValueError):
            study.check_predictions(logits, histories)

    def test_paired_seed_averaging_preserves_differences(self):
        mask = np.ones(4, bool)
        labels = np.array([0, 1, 0, 1])
        pop = study.metrics.depth.Population(
            np.array([0, 0, 1, 1]), labels, np.eye(8)[labels], mask, mask
        )
        histories = np.array([[[-1], [0], [-1], [2]], [[1], [-1], [3], [-1]]])
        logits = np.stack([np.tile(np.eye(8)[labels], (2, 1, 1)), np.zeros((2, 4, 8))])
        results, summary = study.reduce_predictions("ravdess", pop, histories, logits)
        np.testing.assert_allclose(results["switch_accuracy"], [1, 0.5, 1, 0.5])
        self.assertEqual(summary["majority_switch"]["eligible"], 4)
        self.assertEqual(summary["first"]["eligible"], 4)
        self.assertIsNone(summary["majority_stable"]["accuracy"])
