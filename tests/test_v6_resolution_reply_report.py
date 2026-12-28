import unittest
from copy import deepcopy
from unittest.mock import patch

from scripts import v6_resolution_reply_report as report


class Audit(unittest.TestCase):
    def test_baselines_are_action_specific(self):
        self.assertEqual(report.baseline("random"), "text_random")
        self.assertEqual(report.baseline("text_random"), "text_random")
        self.assertEqual(report.baseline("reversed"), "text_ordered")
        self.assertEqual(report.baseline("disabled"), "untuned_text")
        with self.assertRaises(ValueError):
            report.baseline("text_disabled")

    def test_early_wins_cannot_mask_generation_reversal(self):
        demanded = report.job.PLAN["evaluation"]["direct_controls"]
        arms = {
            k: {"script": {s: {"both": 3} for s in ("A", "B", "C")}, "unique": {"at_limit": 0}}
            for k in demanded
        }
        arms["ordered"] = {
            "script": {s: {"both": 5} for s in ("A", "B", "C")},
            "unique": {"at_limit": 0},
        }
        effect = {
            k: {"primary": {m: {"delta": 0.06, "interval": [0.01, 0.09]} for m in ("both", "free")}}
            for k in demanded
        }
        self.assertTrue(report.gate(arms, effect)["passed"])
        for k in demanded:
            for metric in ("both", "free"):
                for name, val in (("delta", 0.0499), ("interval", [0.0, 0.2])):
                    case = deepcopy(effect)
                    case[k]["primary"][metric][name] = val
                    self.assertFalse(report.gate(arms, case)["passed"])
        arms["ordered"]["unique"]["at_limit"] = 1
        self.assertFalse(report.gate(arms, effect)["passed"])
        arms["ordered"]["unique"]["at_limit"] = 0
        arms["mean"]["script"]["A"]["both"] = 5
        arms["mean"]["script"]["B"]["both"] = 6
        self.assertFalse(report.gate(arms, effect)["passed"])

    def test_missing_output_cannot_enter_score(self):
        with (
            patch.object(report.job, "outputs", return_value={"outputs": {}}),
            self.assertRaises(ValueError),
        ):
            report.checked("1" * 32)
