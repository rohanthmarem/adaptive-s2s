import unittest

import numpy as np

from scripts.reasoning_gain_score import (
    check_replay, clustered, compare_pair, fact_retention, summarize, valid_answer,
)


def decode(tokens):
    return " ".join({1: "again", 2: "stay", 3: "wait", 4: " "}[t] for t in tokens)


def answer(word, prefix=0):
    return {"ids": [3] * prefix + [word, 248046], "reason": "stop"}


def judge(a=1, b=2, prefix=0):
    return compare_pair(
        [answer(a, prefix), answer(b, prefix)],
        [[-1.0, -2.0], [-2.0, -1.0]],
        [answer(1, prefix)["ids"], answer(2, prefix)["ids"]], [0, 1], decode, 40,
    )


class ScoreTests(unittest.TestCase):
    def test_exact_both_wins_and_ties(self):
        self.assertTrue(judge()["both"])
        self.assertFalse(judge(2, 1)["both"])
        self.assertFalse(judge(1, 1)["both"])
        self.assertTrue(judge(1, 1)["teacher_both"])
        self.assertFalse(judge(1, 1)["joint"])
        self.assertFalse(judge()["suffix_both"])
        self.assertTrue(judge(prefix=8)["suffix_both"])

    def test_stopping_cap_malformed_and_blank(self):
        self.assertTrue(valid_answer(answer(1), 2, decode)["valid"])
        self.assertTrue(valid_answer({"ids": [1, 1], "reason": "length"}, 2, decode)["capped"])
        for row in (
            answer(4), {"ids": [248046], "reason": "stop"}, {"ids": [248077, 248046], "reason": "stop"},
            {"ids": [1, 248044, 248046], "reason": "stop"}, {"ids": [1, 2], "reason": "length"},
        ):
            self.assertFalse(valid_answer(row, 4, decode)["valid"])
        self.assertEqual(summarize([judge(), judge(2, 1)])["both"], 0.5)

    def test_exact_facts_numbers_and_added_quantity(self):
        self.assertTrue(fact_retention("Please take train 84 to town.", "take train 84 to town")["ok"])
        self.assertFalse(fact_retention("Take train 84 to town at 9.", "take train 84 to town")["ok"])
        self.assertFalse(fact_retention("Take train 840 to town.", "take train 84 to town")["ok"])

    def test_voice_unequal_cluster_sizes_and_empty_clusters(self):
        out = clustered([1, 1, -1], [0, 0, 1], 3, draws=200)
        self.assertAlmostEqual(out["delta"], 1 / 3)
        self.assertTrue(0 < out["used"] < 200)
        self.assertEqual(out["ci"], [-1.0, 1.0])
        self.assertEqual(out, clustered([1, 1, -1], [0, 0, 1], 3, draws=200))
        self.assertRaises(ValueError, clustered, [1], [1], 1)

    def test_blind_replay_exact_greedy_and_finite_teacher(self):
        a, b = [answer(1)], [answer(2)]
        check_replay(a, a, [[-1.0]], [[-1.0000001]])
        self.assertRaises(ValueError, check_replay, a, b, [[-1]], [[-1]])
        self.assertRaises(ValueError, check_replay, a, a, [[-1]], [[-1.01]])
        self.assertRaises(ValueError, check_replay, a, a, [[-1]], [[np.nan]])
