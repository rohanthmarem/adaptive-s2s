import math
import unittest
from copy import deepcopy

from scripts.maptask_context_audit import evidence, validate
from scripts.maptask_context_report import (
    DATASET,
    PIN,
    SPEC,
    check,
    comparison,
    decode,
    scored,
)
from scripts.maptask_context_sensitivity import ORIGINAL, STEPS

RULE = {"cost_request": 1, "cost_ack": 1, "cut_request": 0.5, "cut_ack": 0.5, "membership": 0}


def inputs():
    scores = {"target": [[0, 1], [1, 0]], "next_reply": [0.2, -0.7]}
    return {
        "source": "alpha157",
        "view": "full",
        "protocol": PIN,
        "features": DATASET,
        "base": SPEC["frozen_open_scores"],
        "ids": ["one", "two"],
        "scores": {key: deepcopy(scores) for key in ("dev", "exact", "broad")},
        "rules": {str(b): RULE.copy() for b in SPEC["model"]["budgets"]},
        "fits": {"target": {"iterations": 200, "success": False, "n": 6}},
    }


class ContextReport(unittest.TestCase):
    def test_decision_priority_and_strict_cuts(self):
        self.assertEqual(decode([0, 0], RULE), (0, 1 / 3, -1))
        self.assertEqual(decode([1, 0], RULE)[2], 0)
        self.assertEqual(decode([0, 1], RULE)[2], 1)
        self.assertEqual(decode([-6, -5], RULE)[2], -1)
        margin, p, action = decode([90, 90], RULE)
        self.assertEqual((margin, action), (0, 1))
        self.assertAlmostEqual(p, 0.5)
        self.assertAlmostEqual(decode([1, 2], RULE)[1], math.exp(2) / (1 + math.e + math.exp(2)))

    def test_abstaining_preserves_order_but_never_strict_success(self):
        rows = [
            {
                "id": k,
                "act": act,
                "target": y,
                "speaker": "s",
                "group": "q",
                "dialogue": "a",
                "text": "same",
                "frames": 100,
            }
            for k, act, y in (("one", "check", 1), ("two", "acknowledge", 0))
        ]
        pairs = [("one", "two")]
        base = scored(rows, [[0, 1], [1, 0]], RULE)
        current = scored(rows, [[-6, -5], [1, 0]], RULE)
        numbers = evidence(rows, {"p": pairs}, current, base)
        self.assertEqual((numbers["action_changes"], numbers["request_changes"]), (1, 1))
        self.assertEqual(numbers["matched"]["p"]["rank"], 1)
        self.assertEqual(numbers["matched"]["p"]["both_right"], 0)
        self.assertEqual(numbers["matched"]["p"]["either_abstained"], 1)
        diff = comparison({r["id"]: r for r in rows}, pairs, current, base)
        self.assertEqual(diff["strict_speaker"]["delta"], -1)
        self.assertEqual(diff["rank_speaker"]["delta"], 0)

    def test_arm_checks_cover_all_swaps_and_reject_membership(self):
        expected = inputs()
        check("alpha157/full", expected, expected["ids"])
        changed = []
        for field, value in (("ids", ["two", "one"]), ("protocol", "x"), ("features", "x"), ("view", "none")):
            changed.append({**expected, field: value})
        for variant in ("dev", "broad", "exact"):
            for task in ("target", "next_reply"):
                altered = inputs()
                altered["scores"][variant][task].pop()
                changed.append(altered)
        bad = inputs()
        bad["scores"]["exact"]["target"][0][1] = float("nan")
        changed.append(bad)
        bad = inputs()
        bad["rules"]["0.06"]["membership"] = 0.1
        changed.append(bad)
        for item in changed:
            with self.assertRaises(ValueError):
                check("alpha157/full", item, expected["ids"])

    def test_audit_requires_unchanged_cuts_identity_and_folds(self):
        old = inputs()
        new = {
            **deepcopy(old),
            "original": ORIGINAL,
            "arm": "alpha157/full",
            "maxiter": STEPS,
            "recalibrated": deepcopy(old["rules"]),
        }
        new["fits"]["target"]["iterations"] = STEPS
        new["recalibrated"]["0.06"]["cut_ack"] = 0.3
        validate("full", old, new)
        for key, value in (("iterations", 199), ("iterations", STEPS + 1), ("n", 7)):
            altered = deepcopy(new)
            altered["fits"]["target"][key] = value
            with self.assertRaises(ValueError):
                validate("full", old, altered)
        for key, value in (
            ("original", "x"),
            ("ids", list(reversed(old["ids"]))),
            ("rules", new["recalibrated"]),
        ):
            with self.assertRaises(ValueError):
                validate("full", old, {**new, key: value})
