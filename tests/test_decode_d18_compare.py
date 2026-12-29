from __future__ import annotations

import unittest
from copy import deepcopy

from scripts import decode_d18_compare as compare
from scripts.decode_d18_pilot_guard import Refused
from scripts.decode_d18_shadow_contract import Credit, Panel, digest


def reference(due):
    return {
        "reference": digest("same"), "partials": digest("partials"), "updates": [2, 1],
        "projection": digest("projection"), "status": "ok", "due": due, "fallback": False,
        "abstention": None,
    }


def example(arm, i=0):
    tap = arm == "tap"
    due = 1984 if tap else 2016
    endpoint = reference(due) | {
        "asr": due + (120 if tap else 95), "ready": due + 137, "flush_enter": due + 3,
        "trigger": due + 2 if tap else None, "candidate": due + 30 if tap else None,
        "submitted": int(tap), "reason": "match" if tap else "no_observer",
        "ms": {"flush": 90, "align": 1, "drain": 0.1, "queue": 0, "projection": 4},
    }
    return {
        "id": digest(i), "reference": digest((i, "trace")), "site": "EN", "kind": "regular",
        "block": "A" if i < 12 else "B", "turns": [endpoint], "abandoned": 0, "unfinished": False,
        "packets": 2, "drops": 0, "arrival": [0.25, 0.1], "blocking": [0.5, 40], "cpu_ms": 100, "wall_ms": 200,
    }


def seal():
    ordered = [digest(i) for i in range(24)]
    return Panel(digest(ordered), digest(sorted(ordered)), (digest(ordered[:12]), digest(ordered[12:])))


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.stock, self.tap = example("stock"), example("tap")
        self.turn = self.tap["turns"][0]

    def test_00_scheduled_due_independent_of_arm(self):
        self.assertEqual(compare.pair(self.stock, self.tap), Credit("match", 65, 93, 90))

    def test_01_stock_cap_late_preserves_ideal_even_with_raw(self):
        self.turn["candidate"] = self.turn["due"] + 103
        self.assertEqual(compare.pair(self.stock, self.tap), Credit("late", 0, 93, 17))

    def test_02_changed_reference_clock_and_update_fail(self):
        for key, value in (
            ("reference", digest("drift")), ("projection", digest("offset")), ("updates", [3, 1]),
            ("partials", digest("different")), ("candidate", -1), ("candidate", float("nan")),
            ("trigger", self.turn["flush_enter"] + 1), ("submitted", 2), ("ready", self.turn["asr"] - 1),
            ("reason", "invalid_study"),
        ):
            tap = deepcopy(self.tap)
            tap["turns"][0][key] = value
            with self.subTest(key=key), self.assertRaises(Refused):
                compare.pair(self.stock, tap)
        with self.assertRaises(Refused):
            compare.pair(self.stock, self.tap | {"reference": digest("new")})

    def test_03_exhaustive_zero_rules(self):
        for change, reason in (
            ({"abandoned": 1}, "abandoned"), ({"unfinished": True}, "unfinished"), ({"turns": []}, "missing"),
        ):
            self.assertEqual(compare.pair(self.stock | change, self.tap | change), Credit(reason))
        for reason in ("abstain", "changed", "revoked"):
            self.turn["reason"] = reason
            self.assertEqual(compare.pair(self.stock, self.tap), Credit(reason))
        for row in (self.stock, self.tap):
            row["turns"].append(example("stock")["turns"][0])
        self.assertEqual(compare.pair(self.stock, self.tap), Credit("split"))

    def test_04_fallback_both_and_mismatched(self):
        self.turn.update(fallback=True, reason="fallback")
        with self.assertRaises(Refused):
            compare.pair(self.stock, self.tap)
        self.stock["turns"][0].update(fallback=True)
        self.assertEqual(compare.pair(self.stock, self.tap), Credit("fallback"))

    def test_05_aggregate_all_windows_and_tail(self):
        pairs = [(example("stock", i), example("tap", i)) for i in range(24)]
        for _, tap in pairs[:12]:
            tap["turns"][0]["reason"] = "changed"
        report = compare.aggregate(seal(), pairs, {"stock": 10, "tap": 11})
        self.assertEqual(report["primary"]["median_credit_ms"], 32.5)
        self.assertEqual(report["primary"]["median_zero_cost_upper_ms"], 46.5)
        self.assertFalse(report["consider_followup"])
        self.assertEqual(report["arms"]["stock"]["blocking_ms"]["p95"], 40)
        self.assertEqual(report["arms"]["tap"]["over_32ms"], 24)
        self.assertEqual(report["arms"]["tap"]["events"], 24)
        self.assertNotIn(digest(0), str(report))
        with self.assertRaises(ValueError):
            compare.aggregate(seal(), pairs[::-1], {"stock": 10, "tap": 10})

    def test_06_cpu_and_p95_are_joint_requirements(self):
        pairs = [(example("stock", i), example("tap", i)) for i in range(24)]
        self.assertTrue(compare.aggregate(seal(), pairs, {"stock": 10, "tap": 11})["consider_followup"])
        self.assertFalse(compare.aggregate(seal(), pairs, {"stock": 10, "tap": 11.01})["consider_followup"])
        for _, tap in pairs[:2]:
            tap["turns"][0]["ready"] += 0.25
        report = compare.aggregate(seal(), pairs, {"stock": 10, "tap": 10})
        self.assertEqual(report["ready_p95_delta_ms"], 0.25)
        self.assertFalse(report["consider_followup"])

    def test_07_reject_accidental_stock_observer(self):
        self.stock["turns"][0]["submitted"] = 1
        with self.assertRaises(Refused):
            compare.pair(self.stock, self.tap)
