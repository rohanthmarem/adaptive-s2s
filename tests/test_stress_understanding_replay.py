import unittest

from scripts.stress_understanding_replay import coverage, decide, evidence, outcomes


class CachedEvidenceTests(unittest.TestCase):
    def test_bias_is_removed_before_reading_decision(self):
        scores = {"a": (-10.0, -1.0, True), "b": (-14.0, -1.0, True)}
        self.assertLess(scores["a"][0], scores["a"][1])
        self.assertLess(scores["b"][0], scores["b"][1])
        self.assertEqual(evidence(("a", "b"), scores), 2)
        self.assertEqual(decide(("a", "b"), scores), 0)
        self.assertEqual(decide(("b", "a"), scores), 1)
        self.assertIsNone(decide(("a", "a"), scores))

    def test_subtraction_measures_change_not_absolute_preference(self):
        scores = {"a": (-10.0, -1.0, True), "b": (-14.0, -1.0, True), "c": (-18.0, -1.0, True)}
        self.assertEqual(decide(("a", "b"), scores, ("a", "c")), 1)
        self.assertIsNone(decide(("a", "b"), scores, ("a", "b")))
        row = {"label": 1, "no_cue": ("a", "c"), "cue": ("a", "b"), "shuffle": [("a", "b"), ("a", "c")]}
        measured = outcomes(row, scores, True)
        self.assertEqual(measured["no_cue"], (0.5, 0, 1))
        self.assertEqual(measured["shuffle"], (0.75, 0.5, 0.5))

    def test_uncovered_order_is_never_inferred(self):
        row = {"cue": ["a", "b"], "no_cue": ["c", "d"]}
        status = coverage([row], {"a", "c", "d"})
        self.assertEqual(status["unique_exact"], 3)
        self.assertEqual(status["cue_clips"], 0)
        self.assertEqual(status["complete_clips"], 0)
        with self.assertRaises(KeyError):
            decide(("a", "b"), {"a": (-1.0, -2.0, True)})
