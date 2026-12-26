import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import action_transfer_exposure as risk


class ExposureTest(unittest.TestCase):
    def test_only_postcut_same_track_uses_human_future(self):
        trace = np.zeros((2, 40), np.uint8)
        trace[0, :10] = 144
        trace[0, 10:14] = 100
        trace[1, 10:] = 200
        spans = [
            [200, 400, 0, 3, "complete", 0],
            [320, 510, 0, 5, "backchannel", 0],
            [960, 1080, 0, 3, "complete", 0],
            [431, 449, 0, 0, "unlabeled", 0],
            [400, 600, 1, 0, "complete", 0],
        ]
        result = risk.followup(spans, 0, 320, trace)
        self.assertEqual(
            result,
            {
                "censored": False,
                "manual_ongoing": True,
                "manual_new_start": True,
                "manual_any": True,
                "includes_unknown": True,
                "four_loud_frames": True,
            },
        )
        trace[0, 13] = 99
        result = risk.followup(spans[2:], 0, 320, trace)
        self.assertFalse(result["manual_any"])
        self.assertFalse(result["four_loud_frames"])
        self.assertTrue(result["includes_unknown"])

    def test_censored_last_decision_does_not_become_a_negative(self):
        self.assertEqual(risk.followup([], 0, 320, np.zeros((1, 29), np.uint8)), {"censored": True})
        with self.assertRaises(ValueError):
            risk.followup([], 0, 321, np.zeros((1, 30), np.uint8))

    def test_identification_bounds_keep_unlabeled_launches(self):
        signals = [{"manual_new_start": True}, {}, {"censored": True}, {"manual_any": True}, {}]
        mask = np.array([False, True, False, True, True])
        safe = np.array([False, True, False])
        launched = np.array([True, True, True, True, False])
        record = risk.tally(signals, mask, safe, launched, 1800)
        self.assertEqual(record["known_false"], 1)
        self.assertEqual(record["launched_unscored"], 2)
        self.assertEqual(record["per_channel_hour"], 8)
        self.assertEqual(record["unsafe_fraction_identification_bounds"], [0.25, 0.75])
        self.assertEqual(record["observations_unscored"], {"manual_new_start": 1, "censored": 1})
        self.assertIsNone(risk.tally(signals, mask, safe, np.zeros(5, bool), 1800)["fraction_unscored"])

    def test_locks_checked_before_any_development_rows(self):
        with (
            patch.object(risk.c, "read_selection", return_value=({}, {})),
            patch.object(risk.ro, "decisions") as load,
            self.assertRaisesRegex(ValueError, "validation"),
        ):
            risk.run("a", "")
        load.assert_not_called()

    def test_track_purity_never_changes_scores_or_launch_cut(self):
        population = np.array([1, 1, 2, 3])
        safe = np.array([True, False, True, False])
        scores = np.array([1.0, 0.2, 0.1, 0.7])
        report = risk.by_track(population, safe, scores, scores >= 0.5)
        self.assertEqual(report["single"]["auc"], 1.0)
        self.assertEqual(report["multiple"]["fpr"], 1.0)
        self.assertEqual(report["multiple"]["coverage"], 0.0)
        with self.assertRaises(ValueError):
            risk.by_track(np.array([1, 1, 2, 0]), safe, scores, scores >= 0.5)
