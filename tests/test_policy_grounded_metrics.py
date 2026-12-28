import unittest
from copy import deepcopy
from itertools import product

from scripts import policy_grounded_metrics as metrics
from scripts import policy_reply_score as frozen
from scripts.policy_grounded_author import ContractError
from scripts.policy_reply_mask import display_key


def fixtures():
    clips = [
        {
            "history": [{"role": "assistant", "text": "How can I help?"}],
            "script_text": f"Time {i}?", "script_id": str(i), "speaker": f"speaker {i}",
            "delivery": label,
        }
        for i in range(2) for label in ("neutral", "happy", "sad")
    ]
    panel = {
        "clips": clips, "pairs": [[0, 1], [0, 2], [3, 4], [3, 5]],
        "expressive_pairs": [[1, 2], [4, 5]],
    }
    labels = {
        "one": ("Q0Y", "TPPPP"), "two": ("U0Y", "PTPPP"), "three": ("U0N", "PPTPP"),
        "four": ("QFY", "TPPPP"), "five": ("G0Y", "PPPPP"),
        "unclear": ("???", "?????"), "bad": ("UBY", "OOOOM"),
    }
    grades = {
        display_key(clip, text): code
        for clip in clips[::3] for text, code in labels.items()
    }

    def generated(*texts):
        return {"texts": list(texts) * 2, "lengths": [3] * 6, "limited": [False] * 6}

    replies = {
        "original": generated("four", "two", "three"),
        "core_first": generated("one", "two", "three"),
        "core_last": generated("one", "bad", "three"),
        "shuffled": generated("two", "one", "three"),
        "timing": generated("five", "five", "five"),
        "constant": generated("unclear", "unclear", "unclear"),
        "original_text": generated("five", "five", "five"),
        "core_first_text": generated("four", "four", "four"),
        "core_last_text": generated("one", "one", "one"),
    }
    training = {"original": {"one"}, "core_first": {"two"}, "core_last": {"another example"}}
    return panel, replies, grades, training


class GradingTests(unittest.TestCase):
    def setUp(self):
        self.panel, self.replies, self.grades, self.pools = fixtures()

    def evaluate(self):
        return metrics.evaluate(self.panel, self.replies, self.grades, self.pools, draws=20)

    def test_signed_assignment_matches_frozen_both_directions_and_unknowns(self):
        for a, b, c, d in product("TPOM?", repeat=4):
            first = frozen.Reply("A", "X", "neutral", "a", False, "Q", "0", a + b + "PPP", False, False, False)
            second = frozen.Reply("A", "X", "happy", "b", False, "G", "0", c + d + "PPP", False, False, False)
            self.assertEqual(metrics.signed_recount(first, second), frozen.pair(first, second)["signed"])

    def test_blinded_grades_count_all_occurrences_and_both_panels(self):
        result = self.evaluate()
        self.assertEqual(result["logical"], 54)
        arms = result["arms"]
        first = arms["core_first"]
        self.assertEqual(first["unique"]["usable"], 6)
        self.assertEqual(first["unique"]["natural_usable"], 4)
        self.assertEqual(first["unique"]["natural_Q0"], 2)
        self.assertEqual(first["primary"]["signed"], 4)
        self.assertEqual(first["expressive"]["signed"], 2)
        self.assertEqual(first["distinct_visible"], 6)
        self.assertEqual(first["neutral"]["n"], 2)
        self.assertEqual(arms["original"]["unique"]["flagged_question"], 2)
        self.assertEqual(arms["core_last"]["unique"]["cause"], 2)
        self.assertEqual(arms["constant"]["unique"]["fact_or_unknown"], 6)
        self.assertEqual(arms["constant"]["primary"]["signed"], 0)
        self.assertEqual(arms["shuffled"]["primary"]["reversed"], 2)
        self.assertEqual(first["unique"]["train_collision"], 4)
        self.assertEqual(first["unique"]["own_train_collision"], 2)
        self.assertEqual(first["primary"]["signed_without_collision"], 0)
        self.assertEqual(first["primary"]["signed_without_own_collision"], 2)
        self.assertEqual(first["primary"]["signed_without_templates"], 0)
        self.assertEqual(first["unique"]["cross_script_template"], 6)
        self.assertEqual(result["text_changed_scripts"]["original_text"], 0)
        self.assertFalse(result["evidence"]["promotion"])
        self.assertTrue(result["evidence"]["fewer_flags"])
        self.assertTrue(result["evidence"]["text_flag_rate_worse"])
        self.assertFalse(result["evidence"]["audio_advantage_without_text_deterioration"])
        self.assertIsNone(result["evidence"]["focused_Q0_preserved"])

    def test_right_to_left_transitions_and_cluster_resampling(self):
        result = self.evaluate()
        c = result["contrasts"]["core_first_minus_original"]
        self.assertEqual(c["unique"]["actors"], 2)
        self.assertEqual(c["unique"]["any_fact"]["right_to_left"], {"1_to_0": 2, "0_to_0": 4})
        self.assertEqual(c["unique"]["any_fact"]["lower"], 2)
        self.assertEqual(c["unique"]["any_fact"]["delta"], -2 / 6)
        for bound in c["unique"]["any_fact"]["interval"]:
            self.assertAlmostEqual(bound, -2 / 6)
        self.assertEqual(c["primary"]["signed"]["delta"], 1.0)
        self.assertEqual(c["primary"]["signed"]["right_to_left"], {"0_to_1": 4})
        self.assertEqual(c["expressive"]["signed"]["delta"], 0)
        differential = result["contrasts"]["audio_minus_text_change"]
        self.assertEqual(differential["core_first_minus_original"]["any_fact"]["delta"], -8 / 6)
        self.assertEqual(result, self.evaluate())

    def test_one_factual_neutral_excludes_every_pair_reusing_that_clip(self):
        self.replies["original"]["texts"][3] = "one"
        result = self.evaluate()
        baseline = result["arms"]["original"]
        self.assertEqual(baseline["unique"]["any_fact"], 1)
        self.assertEqual(baseline["primary"]["eligible"], 2)
        self.assertEqual(baseline["expressive"]["eligible"], 2)
        contrast = result["contrasts"]["core_first_minus_original"]
        self.assertEqual(contrast["primary"]["signed"]["delta"], 2 / 4)
        self.assertEqual(contrast["expressive"]["signed"]["delta"], 0)

    def test_one_factual_expressive_excludes_only_pairs_containing_it(self):
        self.replies["original"] = deepcopy(self.replies["core_first"])
        self.replies["original"]["texts"][1] = "bad"
        result = self.evaluate()
        baseline = result["arms"]["original"]
        self.assertEqual(baseline["unique"]["any_fact"], 1)
        self.assertEqual(baseline["primary"]["eligible"], 3)
        self.assertEqual(baseline["expressive"]["eligible"], 1)
        contrast = result["contrasts"]["core_first_minus_original"]
        self.assertEqual(contrast["primary"]["signed"]["delta"], 1 / 4)
        self.assertEqual(contrast["expressive"]["signed"]["delta"], 1 / 2)

    def test_unknown_controls_limits_and_empty_stay_in_denominator(self):
        first = self.replies["core_first"]
        first["texts"][:4] = ["", "<think>", "four", "one"]
        first["limited"][2:4] = [True, True]
        first["lengths"][2:4] = [40, 40]
        report = self.evaluate()["arms"]["core_first"]
        unique = report["unique"]
        self.assertEqual(unique["n"], 6)
        self.assertEqual(unique["screened"], 2)
        self.assertEqual(unique["limited"], 2)
        self.assertEqual(unique["usable"], 2)
        self.assertEqual(unique["flagged_question"], 1)
        self.assertEqual(unique["fact_or_failed"], 4)
        self.assertEqual(unique["focused_Q0"], 0)
        self.assertEqual(unique["visible_Q0"], 1)
        self.assertEqual(report["primary"]["n"], 4)
        self.assertEqual(report["primary"]["signed"], 0)
        self.assertEqual(report["expressive"]["signed"], 1)

    def test_zero_errors_or_script_regression_is_reported(self):
        self.replies["original"] = deepcopy(self.replies["core_first"])
        self.replies["core_first"]["texts"][0] = "bad"
        self.replies["original_text"]["texts"][-1] = "three"
        evidence = self.evaluate()["evidence"]
        self.assertFalse(evidence["original_flags_observed"])
        self.assertFalse(evidence["fewer_flags"])
        self.assertFalse(evidence["no_script_regression"])
        self.assertFalse(evidence["text_consistent"])
        self.assertFalse(evidence["focused_Q0_preserved"])

    def test_repeated_and_zero_weight_actors_are_not_dropped(self):
        self.panel["expressive_pairs"].pop()
        self.panel["pairs"].pop()
        self.panel["clips"].pop()
        for column in self.replies["core_first"].values():
            column.pop()
        rows = metrics.breakdown(
            self.rows_for_first(), "actor", ["speaker 0", "speaker 1"],
        )
        self.assertEqual([x[0] for x in rows["unique"]], [3, 2])
        self.assertEqual([x[0] for x in rows["expressive"]], [1, 0])

    def rows_for_first(self):
        index = metrics.training_index({"one"})
        return metrics.arm_rows(self.panel, self.replies["core_first"], self.grades, index, index)[0]

    def test_reordered_rows_fail_paired_analysis(self):
        a = self.rows_for_first()
        b = self.rows_for_first()
        b["unique"].reverse()
        with self.assertRaises(ContractError):
            metrics.audio_gap(a, b)
        with self.assertRaises(ValueError):
            metrics.compare(a, b, 10)


if __name__ == "__main__":
    unittest.main()
