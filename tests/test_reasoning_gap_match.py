import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from reasoning_gap_match import BASELINE, bound, dev_points, matched


class MatchedTests(unittest.TestCase):
    def test_best_mixture_can_skip_dominated_operating_point(self):
        curve = np.array([[100, 80], [200, 79], [350, 30], [400, 60]])
        value, low, high, proportion = bound(curve, 200)
        self.assertEqual((value, low, high), (60, 0, 2))
        self.assertAlmostEqual(proportion, 0.4)
        self.assertIsNone(bound(curve, 75))
        self.assertEqual(bound(curve, 900)[0], 30)

    def test_dev_choice_has_explicit_fallback(self):
        dev = {
            "fixed": np.tile([50, 400], (13, 1)),
            "plain": np.array([[57, 450], [51, 300]]),
            "strong": np.array([[49, 390], [47, 400], [50, 350]]),
        }
        choice = dev_points(dev)
        self.assertEqual(choice["plain"]["delay_ms"], ["fixed", BASELINE])
        self.assertEqual(choice["plain"]["harm_per_hour"], ["fixed", BASELINE])
        self.assertEqual(choice["strong"]["harm_per_hour"], ["strong", 1])
        self.assertEqual(choice["strong"]["delay_ms"], ["strong", 2])

    def test_paired_repeated_teams_and_infeasible_draws(self):
        candidate = np.tile([30, 350], (5, 1))
        baseline = np.tile([[60, 200], [35, 450]], (5, 1, 1))
        match = matched(candidate, baseline, "harm_per_hour")
        self.assertAlmostEqual(match["gain"], 15.0)
        np.testing.assert_allclose(match["paired95_feasible"], [15, 15])
        self.assertEqual(match["infeasible"], 0)
        reverse = matched(candidate, baseline, "delay_ms")
        self.assertIsNone(reverse["gain"])
        self.assertEqual(reverse["infeasible"], 3125)
        self.assertIsNone(reverse["paired95_feasible"])
