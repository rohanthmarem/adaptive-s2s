import copy
import unittest

import numpy as np

from scripts import run_v6_tone_prefix as job
from scripts import v6_tone_prefix_report as report


class ReplayTest(unittest.TestCase):
    def setUp(self):
        dims = (2, 4, 4, 192)
        names = ("fusion", "shifted", "p40")
        self.logp = {k: np.full(dims, -1 - i, np.float32) for i, k in enumerate(names)}
        self.ids = {
            k: np.full((2, 4, 192), 3 + i, np.int64) for i, k in enumerate(names)
        }
        self.old = copy.deepcopy((self.logp, self.ids))
        for k in names[:2]:
            self.logp[k][..., 32:] = self.logp["p40"][..., 32:]
            self.ids[k][..., 32:] += 11

    def test_replay_allows_only_generated_suffix_to_differ(self):
        rows = report.replay(self.logp, self.ids, *self.old)
        self.assertEqual(rows["changed_replies"], {"fusion": 8, "shifted": 8, "p40": 0})

    def test_replay_rejects_drift_at_either_boundary(self):
        for table, key, index in (
            (self.logp, "fusion", 32),
            (self.logp, "shifted", 31),
            (self.logp, "p40", 89),
            (self.ids, "fusion", 31),
            (self.ids, "shifted", 12),
            (self.ids, "p40", 140),
        ):
            with self.subTest(key=key, index=index):
                table[key][..., index] += 1
                with self.assertRaises(ValueError):
                    report.replay(self.logp, self.ids, *self.old)
                table[key][..., index] -= 1

    def test_closed_paths(self):
        for key in ("", "../../wrong", "a" * 31, None):
            with self.assertRaises(ValueError):
                job.folder(key)

    def test_earlier_result_and_paired_gates_are_required(self):
        def arm(repeats, n):
            return {
                "repeated_trigrams": repeats,
                "trigrams": 100,
                "lexical_stop_count": n,
            }

        current = {
            "gate": {"passed": True},
            "diagnostics": {"arms": {"fusion": arm(11, 250)}},
            "metrics": {
                "overlap": {
                    "paired": {k: {"both": {"low": 0.01}} for k in ("p40", "shifted")}
                }
            },
        }
        prior = {"diagnostics": {"arms": {"fusion": arm(27, 236)}}}
        self.assertTrue(report.additional(current, prior)["passed"])
        current["gate"]["passed"] = False
        self.assertFalse(report.additional(current, prior)["passed"])
        current["gate"]["passed"] = True
        current["metrics"]["overlap"]["paired"]["shifted"]["both"]["low"] = 0
        self.assertFalse(report.additional(current, prior)["passed"])
        current["metrics"]["overlap"]["paired"]["shifted"]["both"]["low"] = 0.01
        for vals in (arm(27, 266), arm(5, 236)):
            current["diagnostics"]["arms"]["fusion"] = vals
            self.assertFalse(report.additional(current, prior)["passed"])
