import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from scripts import policy_hvb_data as data
from scripts import policy_hvb_fit as fit
from scripts import policy_hvb_score as score


def item(i):
    return fit.Query(
        f"private-{i}", f"call-{i}", f"person-{i // 2}", f"operator-{i % 12}", "test",
        "that is right", "which branch", (("agent", "which branch"),),
        700 + i % 2, 10, 600, 1, 400, 200, 400,
    )


def predictions(items):
    n = len(items)
    truth = [int(i % 2) for i in range(n)]
    arms = {arm: [0.5] * n for arm in fit.ARMS}
    arms["full"] = [0.9 if value else 0.1 for value in truth]
    arms["swap"] = [1 - x for x in arms["full"]]
    return {
        "tokens_sha256": data.key([q.token for q in items]), "arms": arms,
        "pairs": [list(pair) for pair in fit.match(items)], "permutation": fit.permutation(items),
    }


class Reference(unittest.TestCase):
    def test_multi_label_positive_negative_unknown_and_never_fallthrough(self):
        rows = [
            ("terminal", None), ("caller_continuation", None), ("overlap", None), ("simultaneous", None),
            ("gap_or_inversion", None), ("agent", []), ("agent", None), ("agent", ["other"]),
            ("agent", ["acknowledge", "Question-Check"]), ("agent", ["question_general", "question_repeat"]),
            ("agent", ["statement_close", "thanks"]), ("agent", ["statement_instruct", "other"]),
            ("agent", ["outside label set"]),
        ]
        refs = score.decode(rows)
        self.assertEqual([r.y for r in refs], [None] * 8 + [1, 1, 0, 0, None])
        audit = score.support([item(i) for i in range(len(rows))], refs)
        self.assertEqual(audit["rows"], len(rows))
        self.assertEqual(audit["scored"], 4)
        self.assertEqual(audit["funnel"]["missing_acts"], 2)
        self.assertEqual(audit["mixed"], 1)
        self.assertEqual(audit["multiple_questions"], 1)
        self.assertIn("unrecognized_act_vocabulary", audit["failures"])
        self.assertNotIn("outside label set", str(audit))
        self.assertEqual(sum(audit["funnel"].values()), len(rows))
        with self.assertRaises(ValueError):
            score.decode([("overlap", ["question_general"])])

    def test_professional_ontology(self):
        for tag in ("question_check", "question_general", "question_repeat"):
            self.assertEqual(score.decode([("agent", [tag])])[0].y, 1)
        for tag in ("answer_agree", "answer_dis", "answer_general", "apology", "thanks", "acknowledge",
                    "statement_close", "statement_problem", "statement_instruct", "statement_general",
                    "statement_open", "self", "backchannel", "disfluency"):
            self.assertEqual(score.decode([("agent", [tag])])[0].y, 0)


class Metrics(unittest.TestCase):
    def test_equal_issue_and_threshold_tie(self):
        q = [item(0), item(1), replace(item(2), issue=item(1).issue, agent=item(1).agent, caller=item(1).caller)]
        report = score.measure(q, np.array([0, 1, 1]), np.array([.5, 1., 1.]))
        self.assertEqual(report["confusion"], {"tp": 2, "fp": 1, "tn": 0, "fn": 0})
        self.assertAlmostEqual(report["brier"], .125)
        self.assertAlmostEqual(report["micro_brier"], 1 / 12)
        self.assertAlmostEqual(report["balanced_accuracy"], .5)

    def test_one_draw_per_person_shared_by_roles_and_pairs(self):
        q = [replace(item(0), caller="a", agent="b"), replace(item(1), caller="b", agent="a"),
             replace(item(2), caller="a", agent="c")]
        actors = {"a": 0, "b": 1, "c": 2}
        draws = np.array([[2, 3, 4], [1, 5, 0]])
        np.testing.assert_array_equal(score.multiplicities(draws, actors, [(x.caller, x.agent) for x in q]),
                                      [[6, 6, 8], [5, 5, 0]])
        np.testing.assert_array_equal(score.multiplicities(draws, actors, [("a", "b", "a", "c")]), [[24], [0]])

    def test_confirmation_all_arms_and_inadequate_strata(self):
        items = [item(i) for i in range(144)]
        pred = predictions(items)
        refs = score.decode([("agent", ["question_check" if i % 2 else "statement_close"]) for i in range(144)])
        with patch.dict(score.CONFIG, bootstrap=128, minimum_valid=100):
            report = score.grade(items, refs, pred, lambda: None)
            self.assertEqual(report, score.grade(items, refs, pred, lambda: None))
            self.assertTrue(report["high_bar"])
            self.assertEqual(report["matched"]["both_scored"], 72)
            self.assertEqual(report["matched"]["discordant"], 72)
            self.assertEqual(report["matched"]["arms"]["full"]["both_correct"], 72)
            self.assertAlmostEqual(report["matched"]["arms"]["prior"]["concordance"], .5)
            self.assertAlmostEqual(report["comparisons"]["small"]["gain"], .24)
            self.assertAlmostEqual(report["comparisons"]["small"]["lower95"], .24)
            self.assertAlmostEqual(report["matched"]["swap"]["gain"], .8)
            self.assertEqual(set(report["arms"]), set(fit.ARMS))
            self.assertNotIn("private-", str(report))
            self.assertNotIn("which branch", str(report))
            self.assertFalse(report["promotion"])
            pred["arms"]["small"] = pred["arms"]["full"]
            self.assertFalse(score.grade(items, refs, pred, lambda: None)["high_bar"])
            refs = score.decode([("terminal", None)] * 120) + refs[120:]
            limited = score.grade(items, refs, pred, lambda: None)
            self.assertFalse(limited["high_bar"])
            self.assertIn("scored", limited["support"]["failures"])
            self.assertEqual(limited["matched"]["both_scored"], 12)
            self.assertEqual(limited["matched"]["excluded"], 60)
            self.assertTrue(limited["matched"]["insufficient"])

    def test_zero_reference_or_pairs_stays_in_denominator(self):
        items = [replace(item(i), current=f"code {i}") for i in range(8)]
        pred = predictions(items)
        report = score.grade(items, score.decode([("agent", ["other"])] * 8), pred, lambda: None)
        self.assertFalse(report["high_bar"])
        self.assertEqual(report["support"]["rows"], 8)
        self.assertEqual(report["support"]["scored"], 0)
        self.assertIsNone(report["arms"]["full"]["brier"])
        self.assertEqual(report["matched"]["assigned"], 0)
        self.assertIsNone(report["matched"]["swap"]["lower95"])

    def test_no_silent_reordering_lost_rows_or_swapped_pairs(self):
        items = [item(i) for i in range(8)]
        refs = score.decode([("agent", ["question_general"])] * 8)
        for mutation in ("short", "nonfinite", "pairs", "shuffle", "identity"):
            pred = predictions(items)
            if mutation == "short":
                pred["arms"]["full"].pop()
            elif mutation == "nonfinite":
                pred["arms"]["full"][0] = float("nan")
            elif mutation == "pairs":
                pred["pairs"] = []
            elif mutation == "shuffle":
                pred["permutation"] = list(range(8))
            else:
                pred["tokens_sha256"] = "bad"
            with self.assertRaises(ValueError):
                score.grade(items, refs, pred, lambda: None)


if __name__ == "__main__":
    unittest.main()
