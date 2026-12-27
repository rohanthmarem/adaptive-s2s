import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_reasoning_floor import OUTPUT, PLAN, PLAN_HASH, change, matches, metrics
from benchmark_reasoning_floor import KEYS, LOCK, source_hashes
from reasoning_floor_data import digest
from reasoning_floor_score import RESULTS


class FrozenAccounting(unittest.TestCase):
    def test_data_and_code_are_bound(self):
        plan = json.loads(PLAN.read_text())
        lock = json.loads(LOCK.read_text())
        self.assertEqual(digest(PLAN), PLAN_HASH)
        self.assertEqual(digest(RESULTS), plan["results_sha256"])
        self.assertEqual(digest(LOCK), plan["lock_sha256"])
        self.assertEqual(lock["predictions_sha256"], plan["predictions_sha256"])
        self.assertEqual(lock["source"], source_hashes())
        self.assertFalse(lock["class_counts_and_acts_opened_for_evaluation"])

    def test_equal_weight_across_teams_not_words(self):
        delta = change([1, 1, 1, -1], ["a", "a", "a", "b"])
        self.assertEqual(delta["mean"], 0.0)
        self.assertEqual(delta["pooled_sum"], 2.0)
        self.assertEqual(delta["leave_one_out"], [-1.0, 1.0])
        self.assertEqual(delta["teams_win_tie_loss"], [1, 0, 1])
        with self.assertRaises(ValueError):
            change([0, 1], ["a", "a"])

    def test_heterogeneous_bucket_never_supplies_an_endpoint(self):
        meta = np.array(
            [
                (b"b", "group", "left", "yeah", 3, True, False),
                (b"a", "group", "left", "yeah", 3, True, False),
                (b"d", "group", "left", "yeah", 3, True, False),
                (b"c", "group", "left", "yeah", 3, False, False),
                (b"e", "group", "right", "yeah", 3, True, False),
            ],
            dtype=KEYS,
        )
        y = np.array([0, 0, 2, 2, 2])
        self.assertEqual(matches(meta, y, range(5)), [(1, 2)])
        self.assertEqual(matches(meta, y, reversed(range(5))), [(1, 2)])

    def test_correct_role_is_distinct_from_a_confident_action(self):
        p = np.array(
            [
                [0.8, 0.1, 0.1, 0],
                [0.1, 0.6, 0.2, 0.1],
                [0.3, 0.1, 0.6, 0],
                [0.1, 0.05, 0.05, 0.8],
            ]
        )
        y = np.arange(4)
        state, classes = metrics(p, y, None, [], False)
        self.assertEqual(int(state["role_correct"].sum()), 4)
        self.assertEqual(int(state["utility"].sum()), 1)
        self.assertEqual(classes["acknowledge"], [1, 1, 0])
        self.assertEqual(classes["passive"], [1, 1, 1])
        self.assertEqual(classes["defer"], [1, 1, 0])

    def test_published_primary_and_blocked_pairs_reconcile(self):
        audit = json.loads(OUTPUT.read_text())
        initial = json.loads(RESULTS.read_text())
        panel = audit["panels"]["feedback"]
        self.assertEqual(panel["pairs"], initial["matched_pairs"]["feedback"]["pairs"])
        self.assertEqual(panel["n"], initial["panels"]["feedback"]["n"])
        effects = panel["effects"]["fused_minus_context"]
        self.assertAlmostEqual(
            effects["utility"]["mean"] * 100,
            initial["primary"]["mean_utility_difference_per100"],
            places=4,
        )
        for name, aligned in panel["retention"].items():
            base = initial["panels"]["feedback"]["arms"][name]
            self.assertEqual(sum(row[2] for row in aligned.values()), base["right"])
            self.assertEqual(sum(row[0] for row in aligned.values()), panel["n"])
            self.assertAlmostEqual(
                sum(row[1] for row in aligned.values()) / panel["n"],
                base["accuracy"],
                places=6,
            )
