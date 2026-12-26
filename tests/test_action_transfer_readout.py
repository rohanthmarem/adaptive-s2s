import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import action_transfer_readout as ro
from action_transfer_stage import fold


class DraftReadoutTest(unittest.TestCase):
    def test_ties_decline_and_lowest_risk_choice(self):
        safe = np.array([True, False, True, False, True, False])
        scores = np.array([6.0, 5.0, 4.0, 3.0, 3.0, 3.0])
        self.assertEqual(ro.threshold(safe, scores, cap=0.34), 4.0)
        self.assertEqual(ro.threshold(safe, scores, cap=0.0), 6.0)
        tied = np.ones(len(scores))
        self.assertIsNone(ro.threshold(safe, tied))
        self.assertFalse(ro.launch(tied, None).any())
        self.assertEqual(ro.auc(safe, tied), 0.5)
        self.assertIsNone(ro.auc(~np.ones(3, bool), np.zeros(3)))
        with self.assertRaises(ValueError):
            ro.threshold(np.ones(3, bool), np.arange(3.0))

    def test_threshold_matches_exhaustive_finite_search(self):
        rng = np.random.default_rng(111)
        for _ in range(20):
            scores = rng.integers(0, 10, 32)
            safe = np.arange(32) % 3 == 1
            options = []
            for cut in [None, *np.unique(scores).tolist()]:
                selected = ro.launch(scores, cut)
                tp = selected[safe].sum()
                fp = selected[~safe].sum()
                if fp / (~safe).sum() <= 0.1:
                    options.append((tp, -fp, cut))
            self.assertEqual(ro.threshold(safe, scores), max(options)[2])

    def test_resampling_matches_literal_duplicated_sessions_including_ties(self):
        source = np.array([0, 0, 0, 1, 1, 2, 2, 3, 3, 3, 3])
        safe = np.array([True, False, True, True, False, False, False, True, True, True, False])
        scores = np.array([1, 1, 2, 4, 2, 0, 3, 1, 3, 4, 0], float)
        draws = ro.paired_draws(safe, source, 40)
        selected = scores > 2
        result = ro.resample(safe, scores, selected, draws)
        for j, counts in enumerate(draws[1]):
            ix = np.repeat(np.arange(len(source)), counts[source].astype(int))
            pos = scores[ix][safe[ix]]
            neg = scores[ix][~safe[ix]]
            diff = pos[:, None] - neg
            truth = (np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / diff.size
            self.assertAlmostEqual(result["auc"][j], truth)
            self.assertAlmostEqual(result["coverage"][j], selected[ix][safe[ix]].mean())
            self.assertAlmostEqual(result["fpr"][j], selected[ix][~safe[ix]].mean())

    def test_unsafe_conditions_and_opportunity_denominators(self):
        safe = np.array([True, True, False, False, False, False])
        labels = np.array(["complete", "complete", "complete", "incomplete", "backchannel", "wait"])
        reentry = np.array([False, False, True, True, False, False])
        scores = np.array([0.9, 0.1, 0.8, 0.2, 0.7, 0.0])
        report = ro.metrics(safe, labels, reentry, scores, scores > 0.5)
        self.assertEqual(report["true"], 1)
        self.assertEqual(report["false"], 2)
        self.assertEqual(report["coverage"], 0.5)
        self.assertEqual(report["fpr"], 0.5)
        self.assertEqual(report["hypothetical_lead_per_safe_ms"], 320.0)
        self.assertEqual(report["manual_complete_with_resumption"]["starts"], 1)
        self.assertEqual(report["manual"]["backchannel"]["rate"], 1.0)
        self.assertAlmostEqual(report["unsafe_fraction_launched"], 2 / 3)
        self.assertAlmostEqual(report["resumption_fraction_launched"], 1 / 3)

    def test_constant_columns_finite_and_no_dev_centering(self):
        train = [np.array([[1.0, 0.0, 8.0], [3.0, 0.0, 7.0]]), np.array([[-1.0], [1.0]])]
        transform = ro.Transform.fit(train)
        x = transform.apply(train)
        np.testing.assert_allclose(x.mean(0), np.zeros(4))
        self.assertAlmostEqual(x[0, 0], -1 / np.sqrt(3))
        self.assertEqual(x[0, 1], 0.0)
        self.assertEqual(x[0, -1], -1.0)
        test = transform.apply([np.array([[7.0, 0.0, 7.0]]), np.array([[12.0]])])
        self.assertAlmostEqual(test[0, 0], 5 / np.sqrt(3))
        self.assertEqual(test[0, -1], 12.0)

    def test_development_cannot_load_hidden_decisions(self):
        with (
            patch.object(ro, "read_manifest", side_effect=AssertionError("Unexpected read")),
            self.assertRaisesRegex(ValueError, "Unreleased"),
        ):
            ro.decisions("evaluation")
        source = next(
            f"test{i}_seg1_active.json" for i in range(300) if fold(f"test{i}_seg1_active.json") == "dev"
        )
        with (
            patch.object(ro, "read_manifest", return_value={"train": [{"clip": source}]}),
            self.assertRaisesRegex(ValueError, "leakage"),
        ):
            ro.decisions("train")

    def test_unequal_keys_fail_even_for_equal_sizes(self):
        keys = np.array([[0, 352], [0, 864]])
        data = ro.Decisions(
            "dev",
            [{"audio": "00"}],
            [np.array([0, 1])],
            [keys],
            np.zeros((2, 16)),
            np.array([True, False]),
            np.array(["complete", "wait"]),
            np.array([False, False]),
            np.array(["a", "a"]),
            {"feature_digests": {}},
        )
        import tempfile

        with tempfile.TemporaryDirectory() as directory, patch.object(ro.draft, "FEATURES", Path(directory)):
            row = data.rows[0]
            path = ro.draft.cache_path(row, "raw")
            ro.draft.save(path, ro.draft.stamp(row, "raw"), ids=keys[::-1], ordered=np.zeros((2, 4)))
            with self.assertRaisesRegex(ValueError, "Unmatched"):
                data.features("raw", "ordered")
