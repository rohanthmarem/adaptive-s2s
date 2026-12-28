import copy
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import v6_speaker_eval as held
from scripts import v6_speaker_score as score


class Acceptance(unittest.TestCase):
    def setUp(self):
        self.effect = {
            f"{a}-{b}": {
                "equal_domain": {"listener_ce": {"delta": -0.015, "ci": [-0.022, -0.001]}},
                "cremad": {"majority_accuracy": {"delta": -0.02}},
                "ravdess": {"majority_accuracy": {"delta": 0.03}},
            }
            for a, b in score.POLICY["compare"]
        }

    def test_criteria_are_conjunctive(self):
        self.assertTrue(all(score.criteria(self.effect).values()))
        for name in ["wide.shared.12", "permuted"]:
            for key, invalid in [("delta", -0.014999), ("ci", [-0.02, 0.0])]:
                copy_effect = copy.deepcopy(self.effect)
                copy_effect["speaker-" + name]["equal_domain"]["listener_ce"][key] = invalid
                self.assertFalse(all(score.criteria(copy_effect).values()))
        for d in ["cremad", "ravdess"]:
            copy_effect = copy.deepcopy(self.effect)
            copy_effect["speaker-wide.shared.12"][d]["majority_accuracy"]["delta"] = -0.0201
            self.assertFalse(all(score.criteria(copy_effect).values()))
        self.effect["speaker-mixed.matched"]["equal_domain"]["listener_ce"]["delta"] = 0.0005
        self.assertFalse(all(score.criteria(self.effect).values()))

    def test_missing_frozen_fit_disallows_held_forecast(self):
        with (
            patch.object(held.train, "sources", return_value=(Path("not/exposed"), {})),
            patch.object(held.prior, "manifest", return_value=(None, {}, None)),
            self.assertRaises(ValueError),
        ):
            held.sources()

    def test_incomplete_seed_or_distribution_blocks_scoring(self):
        arms = score.expected()
        self.assertTrue(all(len(c) == 3 for c in arms.values()))
        table = {model: Path(model) for keys in arms.values() for model in keys}
        self.assertEqual(score.required(table), table)
        extra = table | {"not_requested": Path("x")}
        self.assertEqual(score.required(extra), table)
        for name in table:
            subset = {k: v for k, v in table.items() if k != name}
            with self.assertRaises(ValueError):
                score.required(subset)
        with (
            patch.object(held, "committed", return_value={"models": 2}),
            patch.object(held, "inventory", return_value={"models": 1}),
            self.assertRaises(ValueError),
        ):
            held.verified()
