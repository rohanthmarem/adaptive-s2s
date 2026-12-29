import unittest

import numpy as np

from scripts import v6_reversal_data as data
from scripts import v6_reversal_metrics as score


def fixtures():
    rows = []
    labels = {}
    for i, task in enumerate(data.design("dev")):
        for c in data.quartet(task):
            token = len(rows) + 17
            labels[token] = c.chosen
            rows.append([token, 248046] + [-1] * 190)
    truth = np.array(rows, dtype=np.int64)
    outputs = {arm: truth.copy() for arm in ("base", "ce", "dpo")}
    outputs["no_cue"] = truth[::2].copy()
    outputs["no_preference"] = truth.reshape(40, 4, -1)[:, :2].reshape(80, -1).copy()

    def decode(ids):
        return "".join(labels.get(x, " ") for x in ids)

    return outputs, decode


class Judgment(unittest.TestCase):
    def test_all_authored_targets_and_alternatives(self):
        for task in data.design("train") + data.design("dev"):
            for cell in data.quartet(task):
                found = score.judge(cell.chosen, task.fact, cell.permission)
                self.assertTrue(found["correct"])
                self.assertTrue(found["fact"])
                self.assertFalse(
                    score.judge(cell.chosen, task.fact, not cell.permission)["correct"]
                )
                if cell.rejected:
                    self.assertFalse(
                        score.judge(cell.rejected, task.fact, cell.permission)["correct"]
                    )

    def test_no_automatic_credit_for_a_question_or_fact(self):
        fact = "review the saved plan for day 409"
        for text in (
            "You can " + fact + "?",
            "Would you like to " + fact + ".",
            "Can you guess?",
            "Sure. Would you like to " + fact + "?",
            "Would you like to " + fact + "? I did it.",
            "You can " + fact + " and have a rest!",
            "Please " + fact + "?",
            "Would you like to not " + fact + "?",
            fact + "?",
            fact + "<|im_end|>",
            fact + "..",
            "How are you?",
            "",
        ):
            for want in (True, False):
                with self.subTest(text=text, want=want):
                    self.assertFalse(score.judge(text, fact, want)["correct"])
        self.assertFalse(score.judge(fact + "2", fact, False)["fact"])
        self.assertFalse(score.judge("x" + fact, fact, False)["fact"])
        self.assertTrue(score.judge("I understand. I can " + fact + ".", fact, True)["fact"])
        self.assertTrue(
            score.judge("I’d suggest you  " + fact.upper() + ".", fact, False)["correct"]
        )
        self.assertTrue(score.judge("Please, " + fact, fact, False)["correct"])
        self.assertTrue(score.judge("Shall we " + fact + "?", fact, True)["correct"])

    def test_identical_all_correct_fails_incremental_claim(self):
        raw, decode = fixtures()
        result = score.evaluate(raw, decode)
        self.assertFalse(result["passed"])
        self.assertEqual(result["comparisons"]["ce"]["low"], 0)
        self.assertEqual(result["arms"]["dpo"]["cross"]["quartets"], 32)
        self.assertEqual(result["arms"]["dpo"]["override"]["rows"], 16)
        for arm in ("dpo_reversed_rule", "dpo_opposite_cue", "no_cue", "no_preference"):
            self.assertEqual(result["arms"][arm]["cross"]["quartets"], 0)
            self.assertEqual(result["arms"][arm]["fixed"]["quartets"], 4)
        self.assertEqual(result["arms"]["no_cue"]["cross"]["strict"], 64)
        self.assertEqual(result["arms"]["dpo_reversed_rule"]["cross"]["strict"], 0)

    def test_intervals_and_gate_depend_on_topic_and_controls(self):
        raw, decode = fixtures()
        for key in ("base", "ce"):
            raw[key][:40] = raw[key][:40].reshape(10, 4, 192)[:, [1, 0, 3, 2]].reshape(40, 192)
        result = score.evaluate(raw, decode)
        self.assertEqual(result, score.evaluate(raw, decode))
        self.assertTrue(result["passed"])
        self.assertEqual(result["comparisons"]["ce"]["net"], 10)
        self.assertEqual(result["comparisons"]["ce"]["delta"], 10 / 32)
        self.assertGreater(result["comparisons"]["ce"]["low"], 0)
        raw["dpo"][128:, 0] = 254
        self.assertFalse(score.evaluate(raw, decode)["passed"])

    def test_cap_counts_include_the_stop(self):
        raw, decode = fixtures()
        for i, n in enumerate((32, 48, 49, 192)):
            row = raw["dpo"][i * 4]
            row[1 : n - 1] = 2
            row[n - 1] = 248044
        raw["dpo"][16, 1:] = 2
        raw["dpo"][20, :2] = [248046, -1]
        panel = score.evaluate(raw, decode)["arms"]["dpo"]["cross"]
        self.assertEqual(panel["strict"], 124)
        self.assertEqual(panel["empty"], 1)
        self.assertEqual(panel["capped"], 1)
        self.assertEqual(panel["by_cap"], {"32": 27, "48": 28, "64": 29, "192": 30})
        self.assertEqual(panel["stops"], {"248044": 4, "248046": 123})
        self.assertGreater(panel["repeat3"], 0)

    def test_incomplete_or_duplicated_runs_fail(self):
        raw, decode = fixtures()
        row = raw["dpo"].copy()
        for x in (
            row.astype(np.int32),
            row[:-1],
            np.concatenate((row, row)),
            row[:, ::-1],
            row[:, :-1],
        ):
            with self.assertRaises(ValueError):
                score.evaluate(raw | {"dpo": x}, decode)
        for i in (-2, 248320, 248046, -1):
            bad = row.copy()
            bad[0, 0] = i
            with self.assertRaises(ValueError):
                score.evaluate(raw | {"dpo": bad}, decode)
        for arm in raw:
            with self.assertRaises(ValueError):
                score.evaluate({k: v for k, v in raw.items() if k != arm}, decode)
        bad = row.copy()
        bad[0, 1] = 18
        with self.assertRaises(ValueError):
            score.evaluate(raw | {"dpo": bad}, decode)
