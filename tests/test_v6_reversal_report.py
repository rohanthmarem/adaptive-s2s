import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from scripts import v6_reversal_report as report


class Receipt(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        self.script = self.path / "outputs.npz"
        self.answers = {}
        self.timing = {}
        for k, n in report.scoring.ARMS.items():
            ids = np.full((n, 192), -1, dtype=np.int64)
            ids[:, 0] = 248046
            ids[0, :2] = [72, 248044]
            ids[-1, :] = 765
            self.answers[k] = ids
            r = 4 if n == 160 else 2
            self.timing[k] = {
                "rows": n,
                "tokens": n + 192,
                "capped": 1,
                "stops": {"248046": n - 2, "248044": 1},
                "elapsed_s": 12.5,
                "first_token_s": 0.04,
                "later_token_s": 0.01,
                "replay_rows": r,
                "replay_tokens": r + 1,
            }
        np.savez(self.script, **self.answers)

    def test_stopped_and_capped(self):
        result = report.trajectories(self.script, self.timing)
        for arm, matrix in self.answers.items():
            np.testing.assert_array_equal(result[arm], matrix)

    def test_corrupted_replay_or_missing_trajectories(self):
        v = self.timing["no_cue"]
        for field, bad in [
            ("replay_tokens", 4),
            ("capped", 0),
            ("first_token_s", True),
            ("later_token_s", None),
            ("elapsed_s", float("nan")),
            ("rows", 160),
        ]:
            with (
                self.subTest(field=field),
                patch.dict(v, {field: bad}),
                self.assertRaises(ValueError),
            ):
                report.trajectories(self.script, self.timing)
        self.answers.pop("ce")
        np.savez(self.script, **self.answers)
        with self.assertRaises(ValueError):
            report.trajectories(self.script, self.timing)

    def test_stops_validated_even_when_totals_match(self):
        self.answers["dpo"][0, :2] = [248044, 72]
        np.savez(self.script, **self.answers)
        with self.assertRaises(ValueError):
            report.trajectories(self.script, self.timing)

    def test_common_preference_reference_and_order(self):
        a, b, c = "a" * 64, "b" * 64, "c" * 64
        rows = {}
        for name, h, o in [("first", a, 0), ("ce", b, 1), ("dpo", c, 1)]:
            paired = name == "dpo"
            rows[name] = {
                "steps": 160,
                "rows": 640,
                "controls": 128,
                "pairs": 512 if paired else 0,
                "chosen_tokens": 7200,
                "rejected_tokens": 5500 if paired else 0,
                "loss": 1.4 if paired else 1.0,
                "ce": 1.0,
                "dpo": 0.5 if paired else 0.0,
                "mean_grad_norm": 1.2,
                "peak_grad_norm": 1.8,
                "clipped_steps": 108,
                "order_sha256": str(o) * 64,
                "start_sha256": "d" * 64 if name == "first" else a,
                "reference_sha256": a if paired else None,
                "state_sha256": h,
            }
        hashes = {"first": a, "ce": b, "dpo": c}
        orders = ["0" * 64, "1" * 64]
        report.updates(rows, hashes, orders, 7200, 5500)
        for field, bad in [
            ("order_sha256", "0" * 64),
            ("reference_sha256", b),
            ("state_sha256", a),
            ("start_sha256", c),
            ("pairs", 640),
            ("loss", 1.5),
            ("ce", float("nan")),
            ("mean_grad_norm", 2.0),
            ("clipped_steps", -1),
            ("chosen_tokens", 7201),
        ]:
            with (
                self.subTest(field=field),
                patch.dict(rows["dpo"], {field: bad}),
                self.assertRaises(ValueError),
            ):
                report.updates(rows, hashes, orders, 7200, 5500)

    def test_aggregate_must_replay_from_frozen_source(self):
        marker = {"job": "0" * 32, "proof": "sha"}
        with (
            patch.object(report, "committed", return_value=marker),
            patch.object(
                report, "inspect", return_value=(marker | {"proof": "changed"}, self.answers)
            ),
            self.assertRaises(ValueError),
        ):
            report.frozen()
