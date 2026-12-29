import unittest
from types import SimpleNamespace

import numpy as np

from scripts import v6_polyglot_mix as mix
from scripts import v6_polyglot_score as subject

NAMES = ("self", "foreign", "empty", "repeated_current")
DOMAINS = ("cremad", "ravdess", "italian")


class Comparisons(unittest.TestCase):
    def setUp(self):
        self.rows = {key: dict.fromkeys(DOMAINS, i) for i, key in enumerate(mix.conditions(NAMES))}
        self.prior = {
            name: {key: self.rows[key] for key in mix.REFERENCE} for name in ("scores", "stress")
        }
        self.calls = []
        self.metrics = SimpleNamespace(summarize=lambda values: values, contrasts=self.compare)

    def compare(self, left, right, samples):
        self.assertIs(left, self.rows[mix.PRIMARY])
        self.assertEqual(samples, "shared")
        self.calls.append(right)
        row = {
            "listener_ce": {"delta": -0.015, "ci": [-0.02, -0.01], "valid": 10000},
            "majority_accuracy": {"delta": 0.002, "ci": [-0.006, 0.014], "valid": 10000},
        }
        return dict.fromkeys((*DOMAINS, "equal_domain"), row)

    def run_panel(self, points=None, checks=None):
        return subject.evaluate(
            self.rows if points is None else points,
            self.rows if checks is None else checks,
            "shared",
            self.prior,
            self.metrics,
            DOMAINS,
            NAMES,
            10000,
        )

    def test_replays_and_pairs(self):
        actual = self.run_panel()
        self.assertEqual(actual["scores"], self.rows)
        self.assertEqual(self.calls, [self.rows[key] for key in mix.comparisons(NAMES)])
        self.assertTrue(actual["gate"]["passed"])
        self.assertEqual(len(actual["contrasts"]), 12)
        self.assertEqual(len(actual["stress"]), 28)

    def test_incomplete_or_changed_predictions_fail_before_comparison(self):
        for index in (0, 1):
            for broken in (
                self.rows | {"extra": self.rows["fusion.self"]},
                self.rows | {"fusion.self": {"cremad": 1}},
                self.rows | {"gated.self": dict.fromkeys(DOMAINS, 998)},
            ):
                with self.subTest(index=index), self.assertRaises(ValueError):
                    args = [None, None]
                    args[index] = broken
                    self.run_panel(*args)
        self.assertEqual(self.calls, [])

    def test_trajectory_and_receipt(self):
        old = {"trajectory": {"x": 1}}
        before = {"support": old["trajectory"], "reader": "r", "packet": "a"}
        record = old | {"baseline": "a"}
        subject.check_baseline(record, old, before, "r", "a")
        for change in ({"reader": "bad"}, {"support": {"x": 2}}, {"packet": "c"}):
            with self.assertRaises(ValueError):
                subject.check_baseline(record, old, before | change, "r", "a")
        for change in ({"trajectory": []}, {"baseline": "b"}):
            with self.assertRaises(ValueError):
                subject.check_baseline(record | change, old, before, "r", "a")

    def test_only_exact_same_cohort(self):
        d = {"clips": 6, "speakers": 4, "domains": 3}
        actors = [["a", "b"], ["c", "c"], ["b", "b"]]
        pops = {
            k: SimpleNamespace(actors=np.array(v)) for k, v in zip(DOMAINS, actors, strict=True)
        }
        rows = {k: {"actors": v.actors.tolist()} for k, v in pops.items()}
        subject.check_support(pops, rows, DOMAINS, d)
        for key, count in d.items():
            with self.assertRaises(ValueError):
                subject.check_support(pops, rows, DOMAINS, d | {key: count + 1})
        rows["cremad"]["actors"].reverse()
        with self.assertRaises(ValueError):
            subject.check_support(pops, rows, DOMAINS, d)
