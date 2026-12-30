import json
import math
import unittest

import numpy as np

from scripts import policy_sina_metrics as metrics


class MetricsTests(unittest.TestCase):
    def test_table_metrics_use_midrank_binary_zero_negative_and_fixed_span(self):
        truth = [-0.5, 0.0, 0.5, 1.0]
        row = metrics.table(truth, [-1, -1, 1, 1], np.array([False, True, True, True]))
        self.assertEqual(row["uar_pct"], 75)
        self.assertAlmostEqual(row["spearman"], 2 / math.sqrt(5))
        self.assertAlmostEqual(row["rmse"], math.sqrt(0.375))
        self.assertAlmostEqual(row["nrmse_pct"], 100 * math.sqrt(0.375) / 3.23)

    def test_repeated_styles_and_longer_speakers_do_not_dominate(self):
        rows = [
            {"speaker": speaker, "sentence": script, "style": style}
            for speaker, script, styles in (
                ("first_person", 1, "aabc"), ("first_person", 2, "ab"),
                ("second_person", 1, "ac"), ("tied_person", 2, "ab"), ("singleton", 1, "c"),
            ) for style in styles
        ]
        truth = [0, 1, 2, 3, 0, 1, 0, 1, 1, 1, 0]
        scores = [0, 3, 1, 2, 1, 0, 0, 1, 1, 0, 3]
        result = metrics.paired(rows, truth, {"gated": scores, "prosody": [0] * len(rows)})
        self.assertEqual(result["speakers"], 4)
        self.assertEqual(result["speaker_scripts"], 5)
        stats = result["methods"]["gated"]["cross_style"]
        self.assertEqual(stats["pairs"], 8)
        self.assertEqual(stats["gold_ties"], 1)
        self.assertEqual(stats["directional"], 7)
        self.assertEqual(stats["supported_speakers"], 2)
        self.assertEqual(stats["supported_scripts_by_speaker"], 3)
        self.assertEqual(stats["supported_style_strata"], 5)
        self.assertEqual(stats["micro"], 4 / 7)
        self.assertAlmostEqual(stats["speaker_mean"], 2 / 3)
        self.assertEqual(result["methods"]["prosody"]["cross_style"]["score_ties"], 7)
        self.assertAlmostEqual(result["gated_minus"]["prosody"]["mean"], 1 / 6)
        low, high = result["gated_minus"]["prosody"]["speaker_ci95"]
        self.assertAlmostEqual(low, -1 / 6)
        self.assertAlmostEqual(high, 0.5)
        within = result["methods"]["gated"]["sensitivity"]["within_style"]
        self.assertEqual((within["directional"], within["correct"]), (1, 1))
        self.assertNotIn("first_person", json.dumps(result, allow_nan=False))
        reverse = metrics.paired(rows[::-1], truth[::-1], {"gated": scores[::-1], "prosody": [0] * len(rows)})
        self.assertEqual(result, reverse)

    def test_no_support_is_explicit_and_no_scores_can_disappear(self):
        rows = [{"speaker": "speaker", "sentence": 1, "style": style} for style in ("a", "b")]
        result = metrics.paired(rows, [0, 0], {"gated": [0, 0], "prosody": [1, 1]})
        self.assertIsNone(result["methods"]["gated"]["cross_style"]["speaker_mean"])
        self.assertIsNone(result["gated_minus"]["prosody"]["speaker_ci95"])
        self.assertEqual(result["methods"]["gated"]["cross_style"]["gold_ties"], 1)
        row = metrics.table([0, 0], [1, 1], np.zeros(2, bool))
        self.assertIsNone(row["uar_pct"])
        self.assertIsNone(row["spearman"])
        for bad in ([0], [0, np.nan], [0, np.inf], np.ma.array([0, 1], mask=[0, 1])):
            with self.assertRaises(ValueError):
                metrics.paired(rows, [0, 1], {"gated": bad, "prosody": [1, 0]})
        with self.assertRaises(ValueError):
            metrics.table([0, 1], [0, 1], np.array([0, 1]))
