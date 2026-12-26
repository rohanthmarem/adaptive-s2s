import unittest

import numpy as np

from scripts.maptask_open_calibration import combine, sigmoid_fit, thresholds, upper_cut
from scripts.maptask_open_report import ABSTAIN, ACK, REQUEST, counts, decide, paired


class OpenCalibration(unittest.TestCase):
    def test_sigmoid_is_monotone_and_fits_bias(self):
        slope, bias = sigmoid_fit(np.zeros(10), np.array([True] * 2 + [False] * 8))
        self.assertAlmostEqual(slope, 0, places=4)
        self.assertAlmostEqual(bias, np.log(1 / 4), places=4)
        scores = np.array([-2.0, -1.0, 0.0, 2.0])
        slope, _ = sigmoid_fit(scores, scores <= 0)
        self.assertAlmostEqual(slope, 0, places=4)

    def test_strict_tied_threshold_for_each_negative_stratum(self):
        rng = np.random.default_rng(8)
        labels = np.array([-1] * 220 + [0] * 180 + [1] * 130)
        instruction = np.arange(len(labels)) < 79
        r, a = np.round(rng.uniform(size=(2, len(labels))), 2)
        for budget in (0.01, 0.02, 0.04, 0.05, 0.10):
            cuts = thresholds((r, a), labels, instruction, budget)
            actions = np.array([decide(x, y, cuts) for x, y in zip(r, a, strict=True)])
            for subset in (labels == -1, labels != 1, instruction):
                self.assertLessEqual(np.mean(actions[subset] == REQUEST), budget)
            for subset in (labels == -1, labels == 1):
                self.assertLessEqual(np.mean(actions[subset] == ACK), budget)
        self.assertEqual(upper_cut(np.ones(4), 0.1), 1)
        self.assertEqual(decide(0.4, 0.3, (0.4, 0.3)), ABSTAIN)
        self.assertEqual(decide(0.8, 0.6, (0.4, 0.3)), ABSTAIN)
        self.assertEqual(decide(0.9, 0.6, (0.4, 0.3)), REQUEST)
        self.assertEqual(decide(0.8, 0.7, (0.4, 0.3)), ACK)

    def test_probability_mass_is_limited_by_scope(self):
        values = {
            "scope": np.array([0.2, 0.9]),
            "choice": np.array([0.2, 0.3]),
            "paired": np.array([0.3, 0.9]),
        }
        arms = combine(values)
        self.assertEqual(set(arms), {"ordinary", "joint"})
        for r, a in arms.values():
            np.testing.assert_allclose(r + a, values["scope"])

    def test_abstain_is_not_a_correct_pair_and_out_of_scope_errors_count(self):
        rows = [
            {
                "id": str(i),
                "target": t,
                "act": "instruct" if t is None else "check",
                "speaker": "s",
                "group": "q",
            }
            for i, t in enumerate([1, 0, None])
        ]
        actions = {"0": REQUEST, "1": ABSTAIN, "2": REQUEST}
        scores = {"0": 0.9, "1": 0.4, "2": 0.8}
        metrics = counts(rows, actions)
        self.assertEqual(metrics["request_precision"], 0.5)
        self.assertEqual(metrics["risk"], 0.5)
        self.assertEqual(metrics["other_to_request"], 1.0)
        pair = paired({r["id"]: r for r in rows}, [("0", "1")], scores, actions)
        self.assertEqual(pair["rank"], 1.0)
        self.assertEqual(pair["both_right"], 0)
        self.assertEqual(pair["both_covered"], 0)
