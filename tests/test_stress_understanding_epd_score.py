import itertools
import unittest

from scripts.stress_understanding_epd_predict import bank
from scripts.stress_understanding_epd_score import (
    check_pairs,
    credits,
    delta,
    estimate,
    exact_sign,
    metrics,
    oracle,
)


class HeldScoringTests(unittest.TestCase):
    def setUp(self):
        self.pairs = {"a": "b", "b": "a", "c": "d", "d": "c"}
        q = (("I", "bought", "fresh", "bread"), ("but returned stale bread", "but returned fresh rolls"))
        q2 = (("I", "sold", "fresh", "bread"), q[1])
        self.queries = {"a": q, "b": q, "c": q2, "d": q2}
        self.answers = {
            k: {
                "actor": "F" if k in "ab" else "M",
                "positions": [2 + i % 2],
                "label": i % 2,
                "single": True,
                "exact": True,
            }
            for i, k in enumerate(self.pairs)
        }

    def test_paired_integrity(self):
        check_pairs(self.queries, self.pairs, self.answers)
        for change in ({"actor": "M"}, {"label": 0}, {"positions": [2]}, {"positions": []}):
            data = {**self.answers, "b": {**self.answers["b"], **change}}
            with self.assertRaises(ValueError):
                check_pairs(self.queries, self.pairs, data)

    def test_conditional_coverage_and_strict_pair_success(self):
        values = {"a": 1, "b": 0.5, "c": 1, "d": 1}
        result = estimate(values, self.pairs)
        self.assertEqual(result["accuracy"], 0.875)
        self.assertEqual(result["answered"], 3)
        self.assertEqual(result["both_right"], 1)
        self.assertEqual(result["conditional_accuracy"], 1)
        self.assertEqual(estimate({"a": 0.5}, self.pairs)["pairs"], 0)
        self.assertIsNone(estimate({"a": 0.5}, self.pairs)["conditional_accuracy"])

    def test_prompt_randomization_matches_direct_enumeration(self):
        values = [1, -2, 0.5, 1, 0, 2]
        sums = [
            sum(a * b for a, b in zip(values, signs, strict=True))
            for signs in itertools.product((-1, 1), repeat=len(values))
        ]
        expected = sum(abs(v) >= abs(sum(values)) for v in sums) / len(sums)
        self.assertEqual(exact_sign(values), expected)
        values = {k: 1 for k in self.pairs}
        groups = {k: k in "ab" for k in self.pairs}
        stats = delta(values, {k: 0.5 for k in values}, groups, exact=True)
        self.assertEqual(stats["clusters"], 2)
        self.assertEqual(stats["two_sided_prompt_sign_p"], 0.5)

    def test_precomputed_oracle_reads_entire_focus_span(self):
        data = bank(self.queries, None)
        predictions = oracle(self.queries, self.answers, data)
        self.assertNotIn("other", predictions["a"]["pred"])
        scored = credits(predictions, self.answers)
        self.assertEqual(scored["contrast"], dict.fromkeys(self.pairs, 1))
        self.assertEqual(scored["randomized"], dict.fromkeys(self.pairs, 0.5))
        self.assertEqual(scored["neutral"], dict.fromkeys(self.pairs, 0.5))

    def test_same_prompt_counterfactual_invariant(self):
        groups = {k: q[0] for k, q in self.queries.items()}
        data = {
            k: {
                "pred": {"contrast": i % 2, "neutral": None, "other": 1 - i % 2},
                "mapped": [2 + i % 2],
                "peaks": 1,
                "reference": groups[k],
                "transcript": groups[k],
                "candidates": [1, 1],
                "available": [1, 1],
                "edits": 0,
                "n": 4,
                "gate": False,
            }
            for i, k in enumerate(self.queries)
        }
        report, _ = metrics(data, self.answers, self.pairs, groups)
        self.assertEqual(report["same_input"]["both_right"], 2)
        self.assertEqual(report["diagnostics"]["top1"], 1)
        data["a"]["pred"]["other"] = 0
        with self.assertRaises(ValueError):
            metrics(data, self.answers, self.pairs, groups)
