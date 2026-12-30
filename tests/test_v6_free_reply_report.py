import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from scripts import v6_free_reply_report as report


def example():
    a = np.full((512, 48), -1, np.int64)
    a[:, :2] = [5, 248046]
    a[0, :] = 7
    a[10, :2] = [1, 248044]
    return a


class ReportTests(unittest.TestCase):
    def test_exact_stop_count_and_capped(self):
        a = example()
        self.assertEqual(
            report.counts(a),
            {
                "rows": 512,
                "tokens": 1070,
                "capped": 1,
                "stops": {"248046": 510, "248044": 1},
            },
        )
        for row in (
            [1, 2, -1],
            [248046, 3, -1],
            [1, -1, 248046],
            [248046, 248044, -1],
            [-1, -1, -1],
            [248320, 248044, -1],
        ):
            a = example()
            a[-1, :3] = row
            with self.subTest(row=row), self.assertRaises(ValueError):
                report.counts(a)

    def test_dispatch_includes_delayed_completion_polling(self):
        rows = np.full((12, 10), -1, np.int64)
        rows[:5, :3] = 6
        rows[5:, :7] = 5
        paths = example()[:12]
        visits, sample = report.dispatch(rows, paths)
        self.assertEqual(
            visits,
            {
                "groups": 2,
                "max_group": 7,
                "forward_steps": 53,
                "computed_slots": 275,
                "inactive_slots": 205,
                "polls": 15,
            },
        )
        self.assertEqual(sample, report.counts(paths[:5]))
        b = example()[:49]
        visits, sample = report.dispatch(np.ones((49, 4), np.int64), b)
        self.assertEqual(visits["groups"], 3)
        self.assertEqual(sample["rows"], 24)

    def test_route_outputs_must_include_training_margins_but_no_labels(self):
        d = {k: example() for k in ("plain", "direct", "permission")}
        for arm in ("attention", "mean", "shuffled"):
            d[arm] = np.zeros((3, 512), np.float32)
            d["train_" + arm] = np.zeros((3, 1024), np.float32)
        report.validate(d)
        for bad in (
            d | {"gold": d["mean"]},
            d | {"mean": d["train_mean"]},
            d | {"direct": example()[:511]},
            d | {"plain": example().astype(np.int32)},
            d | {"train_mean": np.full((3, 1024), np.nan, np.float32)},
        ):
            with self.assertRaises(ValueError):
                report.validate(bad)

    def test_unmatched_training_budget_or_untrained_weights_refused(self):
        row = {
            "initial": "0" * 64,
            "final": "1" * 64,
            "order": "2" * 64,
            "parameters": 36864,
            "updates": 256,
            "tokens": 44208,
            "epoch_mean_ce": [1.4, 0.2],
            "max_grad_norm": 2.0,
        }
        other = row | {"final": "3" * 64}
        report.training({"plain": row, "hinted": other})
        for bad in (
            {"order": "5" * 64},
            {"initial": "4" * 64},
            {"final": "0" * 64},
            {"updates": 255},
            {"tokens": 44700},
            {"epoch_mean_ce": [0.1]},
            {"max_grad_norm": float("nan")},
        ):
            with self.assertRaises(ValueError):
                report.training({"plain": row, "hinted": other | bad})

    def test_zero_drift_and_measured_nonzero_drift_both_reported(self):
        row = {
            "exact_sequences": 16,
            "exact_tokens": 200,
            "sequences": 16,
            "tokens": 200,
        }
        report.agreement(row)
        report.agreement(row | {"exact_sequences": 15, "exact_tokens": 198})
        for field, new in (
            ("exact_sequences", 17),
            ("exact_sequences", 15),
            ("exact_tokens", 199),
            ("tokens", 10),
            ("exact_tokens", 201),
            ("sequences", 15),
        ):
            with self.assertRaises(ValueError):
                report.agreement(row | {field: new})

    def test_uncommitted_predictions_block_grade_before_inputs_or_key(self):
        with (
            patch.object(report, "committed", side_effect=ValueError("missing")),
            patch.object(report, "verified") as verified,
        ):
            with self.assertRaisesRegex(ValueError, "missing"):
                report.score()
            verified.assert_not_called()

    def test_existing_receipt_blocks_refreeze(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(report.job, "PRED", Path(tmp) / "seal.json"),
        ):
            report.job.PRED.write_text("existing")
            with self.assertRaises(FileExistsError):
                report.freeze("0" * 32)
            self.assertEqual(report.job.PRED.read_text(), "existing")
