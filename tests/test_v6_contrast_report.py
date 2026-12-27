from copy import deepcopy
from unittest import TestCase

import numpy as np

from scripts import v6_contrast_report as score


class DecisionRuleTest(TestCase):
    def setUp(self):
        self.effects = {
            key: {"global": {"ci": [0.01, 0.06]}, "words": {"delta": 0.01}}
            for key in score.PLAN["measure"]["required"]
        }
        self.pooled = {
            "focus": {"free": {"mean_chrf": 0.32}},
            "uniform": {"free": {"mean_chrf": 0.32}},
        }
        self.readers = {
            name: {"focus": {"free": {"global": 5}}, "shuffled": {"free": {"global": 4}}}
            for name in score.ps.SPEAKERS
        }

    def test_all_predeclared_checks_must_pass(self):
        self.assertTrue(score.gate(self.effects, self.pooled, self.readers)["passed"])
        for key in self.effects:
            for metric, change in [("global", {"ci": [0.0, 0.04]}), ("words", {"delta": 0})]:
                altered = deepcopy(self.effects)
                altered[key][metric] = change
                self.assertFalse(score.gate(altered, self.pooled, self.readers)["passed"])

    def test_preserve_quality_and_reader_directions(self):
        self.pooled["focus"]["free"]["mean_chrf"] = 0.30
        self.assertFalse(score.gate(self.effects, self.pooled, self.readers)["passed"])
        self.pooled["focus"]["free"]["mean_chrf"] = 0.35
        for reader in self.readers:
            altered = deepcopy(self.readers)
            altered[reader]["shuffled"]["free"]["global"] = 5
            self.assertFalse(score.gate(self.effects, self.pooled, altered)["passed"])

    def test_repeated_references_have_to_tie(self):
        choices = np.array([[[4, 5], [4, 5], [8, 7], [0, 0]]])
        logp = np.array([[-1.0, -1.0, -2.0, 0.0]])
        score.check_ties(choices, logp)
        logp[0, 1] = -0.99
        with self.assertRaises(ValueError):
            score.check_ties(choices, logp)

    def test_invalid_recorded_counts_fail(self):
        info = {
            "epoch": 1,
            "validation": 0.5,
            "arm": "pitch",
            "source": "a",
            "target": "b",
            "parameters": 32,
            "loss": [0.8, 0.5, 0.4],
            "branch_rows": 10,
            "branch_tokens": 30,
            "targets": 80,
        }
        selection = (1, 0.5)
        score.check_fit(info, selection, "pitch", "a", "b")
        for field, bad in [
            ("epoch", 2),
            ("target", "a"),
            ("branch_rows", 33),
            ("targets", 26),
            ("branch_tokens", 0),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                score.check_fit(info | {field: bad}, selection, "pitch", "a", "b")
