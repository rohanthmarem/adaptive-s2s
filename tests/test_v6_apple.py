from copy import deepcopy
from unittest import TestCase

from scripts import v6_apple_report as report


def measured(block):
    rows = []
    for i in range(8):
        for arm in report.PLAN["cohort"]["controls"]:
            rows.append(
                {
                    "key": str(i),
                    "arm": arm,
                    "tokens": [1, i + 1, 19],
                    "text_sha": str(i),
                    "limited": False,
                    "reference": True,
                    "one": 1,
                    "first_s": 0.03 if block in (1, 2) else 0.2,
                    "full_s": 0.08 if block in (1, 2) else 0.5,
                    "cpu_s": 0.02,
                }
            )
    return {
        "index": block,
        "backend": report.PLAN["protocol"]["order"][block],
        "stamp": {"pins": "abc"},
        "load_s": 1.0,
        "rows": rows[::-1] if block >= 2 else rows,
    }


class MatchedReplay(TestCase):
    def setUp(self):
        self.blocks = [measured(i) for i in range(4)]

    def test_pairs_by_input_and_counts_each_prompt_once(self):
        score = report.summarize(self.blocks)
        self.assertEqual(score["pairs"], 32)
        self.assertEqual(score["same_tokens"], 32)
        self.assertAlmostEqual(score["all"]["full_s"]["ratio"], 0.16)
        self.assertTrue(score["passed"])

    def test_speed_alone_cannot_qualify(self):
        for block in self.blocks[1:3]:
            for row in block["rows"]:
                if row["arm"] == "zero":
                    row["tokens"][1] = 17
                    row["text_sha"] = "changed"
                    row["reference"] = False
        score = report.summarize(self.blocks)
        self.assertEqual(score["same_tokens"], 24)
        self.assertEqual(score["matching"]["count"], 24)
        self.assertEqual(score["same_first"], 32)
        self.assertEqual(score["by_arm"]["zero"]["same_tokens"], 0)
        self.assertFalse(score["passed"])

    def test_variance_and_limit_consequences_are_visible(self):
        self.blocks[2]["rows"][0]["tokens"] = [9]
        self.blocks[2]["rows"][0]["one"] = 9
        score = report.summarize(self.blocks)
        self.assertFalse(score["stable"])
        self.assertFalse(score["passed"])
        self.assertEqual(score["same_first"], 31)
        self.blocks[1]["rows"][-1]["tokens"] = [9]
        self.blocks[1]["rows"][-1]["one"] = 9
        for i in (1, 2):
            self.blocks[i]["rows"][-1 if i == 1 else 0]["limited"] = True
        score = report.summarize(self.blocks)
        self.assertTrue(score["stable"])
        self.assertFalse(score["passed"])
        self.assertEqual(score["new_unfinished"], 1)

    def test_invalid_receipts_fail_closed(self):
        for key, value in (("stamp", {}), ("index", 0), ("backend", "torch"), ("rows", [])):
            blocks = deepcopy(self.blocks)
            blocks[1][key] = value
            with self.assertRaises(ValueError):
                report.summarize(blocks)
        for key, value in (
            ("key", "7"),
            ("full_s", -1),
            ("first_s", float("nan")),
            ("tokens", []),
            ("reference", False),
        ):
            blocks = deepcopy(self.blocks)
            blocks[0]["rows"][0][key] = value
            with self.assertRaises(ValueError):
                report.summarize(blocks)
