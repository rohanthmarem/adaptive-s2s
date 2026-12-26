import unittest

import numpy as np

from scripts.mapaction_calibrate import (
    SETTINGS,
    actions,
    choose,
    ordered,
    scale,
    score,
    transform,
)


class Calibration(unittest.TestCase):
    def test_negative_slope_is_clamped_and_positives_remain_monotone(self):
        values = np.array([-5, -3, 0, 1, 2, 4], float)
        labels = np.array([0, 0, 0, 0, 1, 1])
        a, b = scale(-values, labels)
        self.assertEqual(a, 0)
        self.assertAlmostEqual(b, np.log(0.5))
        self.assertGreater(scale(values, labels)[0], 0)
        with self.assertRaises(ValueError):
            scale(values, np.ones(6))

    def test_grouped_ties_cannot_be_split(self):
        values = np.array([1, 1, 0.4, 0.4, 0.4, 0.2])
        _, cuts, valid = ordered(values, np.ones(6, bool))
        self.assertEqual(np.flatnonzero(valid).tolist(), [0, 2, 5, 6])
        for i in np.flatnonzero(valid):
            self.assertEqual((values > cuts[i]).sum(), i)

    def test_request_priority_and_coverage_are_consistent(self):
        rng = np.random.default_rng(7)
        truth = np.repeat(np.arange(3), 200)
        x = rng.uniform(0, 0.8, (600, 3))
        x[np.arange(len(x)), truth] += 0.9
        probs = x / x.sum(1, keepdims=True)
        labels = np.column_stack((truth, np.array([0] * 200 + [1] * 200 + [5] * 200), -np.ones(600)))
        pairs = np.column_stack((np.arange(200, 400), np.arange(200)))
        rule = choose(probs, labels, pairs, 0.72, SETTINGS["costs"])
        actual = actions(probs, rule)
        self.assertAlmostEqual((truth[actual == 1] == 1).mean(), rule["oof_precision"])
        self.assertAlmostEqual((actual[truth == 1] == 1).mean(), rule["oof_recall"])
        self.assertAlmostEqual(((actual[:200] == 0) & (actual[200:400] == 1)).mean(), rule["oof_strict"])
        self.assertLessEqual((actual[truth == 2] == 0).mean(), SETTINGS["max_other_ack"])
        self.assertLessEqual((actual[truth == 2] == 1).mean(), SETTINGS["max_other_request"])
        self.assertEqual(
            (actual == 1).tolist(), (score(probs, 1, rule["cost_request"]) > rule["cut_request"]).tolist()
        )

    def test_empty_scope_is_not_forced_to_either_class(self):
        p, choice, reply = transform(np.zeros((3, 3)), np.array([[1, -40], [1, 0], [1, 0]]))
        rule = {"cost_request": 1, "cost_ack": 1, "cut_request": 0.1, "cut_ack": 0.1}
        np.testing.assert_array_equal(actions(p, rule), -1)
        np.testing.assert_array_equal(reply, 0)
        np.testing.assert_array_equal(choice, 0)
