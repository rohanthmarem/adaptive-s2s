import unittest
from itertools import product
from dataclasses import replace

from scripts import policy_confidence_metrics as m


def proposal(i, score, text="red", status="answer"):
    return m.Proposal(str(i), text, status, score, -1 + score, -1 + score)


def scored(i, value, correct):
    return m.Scored(proposal(i, value), correct)


PLAN = {"seed": 31, "draws": 100}


class CalibrationTests(unittest.TestCase):
    def test_threshold_is_highest_inclusive_value_with_predeclared_retention(self):
        rows = [scored(i, i / 20, True) for i in range(20)] + [scored(20, 1, False)]
        result = m.calibrate(rows)
        self.assertEqual((result["exact"], result["keep_at_least"]), (20, 17))
        self.assertEqual(result["thresholds"]["first"], 3 / 20)
        self.assertEqual(result["thresholds"]["length"], -1)
        choices = m.decisions([r.item for r in rows], "first", result["thresholds"]["first"])
        self.assertEqual(m.counts(rows, choices)["retained"], 0.85)
        self.assertFalse(choices["2"])
        self.assertTrue(choices["3"])

    def test_tied_scores_keep_entire_boundary_block(self):
        rows = [scored(i, 0.1 if i < 3 else 0.9, True) for i in range(10)]
        rule = m.calibrate(rows)
        self.assertEqual(rule["keep_at_least"], 9)
        self.assertEqual(rule["thresholds"]["first"], 0.1)
        self.assertTrue(all(m.decisions([r.item for r in rows], "first", 0.1).values()))

    def test_zero_dev_hits_preclude_selection_or_success_claim(self):
        bad = [scored(0, 0.3, False)]
        rule = m.calibrate(bad)
        self.assertTrue(all(v is None for v in rule["thresholds"].values()))
        summary = m.primary(bad, bad, rule, PLAN)
        self.assertIsNone(summary["criterion_met"])
        self.assertEqual(summary["gates"]["first"], summary["ungated"])
        self.assertIsNone(summary["ranking"]["first"]["auroc"])

    def test_gate_decision_is_separate_from_reference_matching(self):
        answers = [proposal(0, 0.4), proposal(1, 0.6, "blue")]
        before = m.decisions(answers, "first", 0.5)
        a = m.evaluate(answers, {"0": "red", "1": "blue"})
        b = m.evaluate(answers, {"0": "cat", "1": "dog"})
        self.assertEqual(before, m.decisions([r.item for r in b], "first", 0.5))
        self.assertNotEqual(m.counts(a, before), m.counts(b, before))

    def test_references_are_exact_full_answers_with_no_substring_credit(self):
        answers = [
            proposal(0, 0.2, "The Red-Boat!"), proposal(1, 0.5, "Possibly blue."),
            proposal(2, 0.2, "a"), proposal(3, 0.4, "12"),
        ]
        labels = {"0": "red boat", "1": "blue", "2": "a", "3": "twelve"}
        self.assertEqual([r.exact for r in m.evaluate(answers, labels)], [True, False, False, False])
        with self.assertRaises(ValueError):
            m.evaluate(answers[:2], labels)
        with self.assertRaises(ValueError):
            m.evaluate(answers + answers[:1], labels)

    def test_abstentions_and_technical_failures_are_distinct(self):
        items = [
            proposal(1, 0.6), proposal(2, 0.2), proposal(3, 0.8, "I don't know.", "abstention"),
            proposal(4, 0, "", "failure"),
        ]
        rows = m.evaluate(items, {str(i): "red" if i == 1 else "blue" for i in range(1, 5)})
        raw = m.counts(rows, m.decisions(items))
        gated = m.counts(rows, m.decisions(items, "first", 0.4))
        self.assertEqual((raw["coverage"], raw["utility"], raw["utility_2"]), (0.5, -0.25, -0.75))
        self.assertEqual((gated["failure"], gated["explicit_abstention"], gated["rejected"]), (1, 1, 1))
        self.assertEqual((gated["utility"], gated["utility_2"]), (0, -0.25))
        self.assertEqual((gated["answered"], gated["correct"], gated["n"]), (1, 1, 4))
        self.assertEqual(m.ranking(rows, "first")["attempted"], 2)
        with self.assertRaises(ValueError):
            m.counts(rows, dict.fromkeys((item.key for item in items), True))

    def test_canonical_abstention_requires_the_full_response(self):
        row = dict(
            key="a", status="ok", answer="I don’t know", first=0.94, minimum=-0.3, disagreement=None
        )
        self.assertEqual(m.proposal(row, "I don't know.").status, "abstention")
        other = m.proposal(row | {"answer": "I don’t know, maybe blue."}, "I don't know.")
        self.assertEqual(other.status, "answer")
        self.assertEqual(other.agreement, -2)

    def test_paired_sign_test_matches_small_exact_cases(self):
        self.assertEqual(m.sign_flip([1, 1, 1, 0]), 0.25)
        self.assertEqual(m.sign_flip([0] * 5), 1)
        self.assertEqual(m.sign_flip([1, -1, 1, -1]), 1)
        with self.assertRaises(ValueError):
            m.sign_flip([0, 1, 2])
        self.assertEqual(m.interval([1, 1], PLAN), [1, 1])

    def test_tie_aware_ranking_and_risk_curve(self):
        rows = [
            scored(0, 0.7, True), scored(1, 0.7, False),
            scored(2, 0.4, False), scored(3, 0.9, True),
        ]
        result = m.ranking(rows, "first")
        self.assertEqual(result["auroc"], 0.875)
        self.assertEqual(result["risk_curve_accepted_wrong"], [[1, 0], [3, 1], [4, 2]])
        self.assertEqual(result, m.ranking(list(reversed(rows)), "first"))
        self.assertEqual(m.ranking(rows, "length")["auroc"], 0.5)
        self.assertAlmostEqual(result["area_over_attempted_tie_blocks"], (2 / 3 + 0.5) / 4)

    def test_expected_uniform_control_matches_gate_coverage_not_outcomes(self):
        rows = [scored(i, i / 4, i >= 2) for i in range(4)]
        items = [r.item for r in rows]
        raw = m.counts(rows, m.decisions(items))
        gated = m.counts(rows, m.decisions(items, "first", 0.5))
        random = m.random_control(raw, gated)
        self.assertEqual(random["answered"], 2)
        self.assertEqual(random["expected_correct"], 1)
        self.assertEqual(random["expected_utility"], 0)
        self.assertEqual(random["expected_utility_2"], -0.25)
        self.assertEqual(gated["utility"], 0.5)
        self.assertEqual(gated["retained"], 1)

    def test_success_requires_both_net_utility_and_retention(self):
        cases = [scored(i, (i + 1) / 10, i >= 5) for i in range(10)]
        good = m.calibrate([scored(0, 0.5, True)])
        high = m.calibrate([scored(0, 0.8, True)])
        self.assertTrue(m.primary(cases, cases, good, PLAN)["criterion_met"])
        self.assertFalse(m.primary(cases, cases, high, PLAN)["criterion_met"])
        with self.assertRaises(ValueError):
            m.primary(cases[:-1], cases, good, PLAN)

    def test_literal_comparison_is_paired_by_key_and_counts_refusals(self):
        literal = [scored(2, 0.1, False), scored(1, 0.7, True), scored(0, 0.2, False)]
        new = [
            scored(0, 0.7, True), scored(1, 0.1, True),
            m.Scored(proposal(2, 0.7, "I don't know", "abstention"), False),
        ]
        accepted = m.decisions([r.item for r in new], "first", 0.6)
        counters = m.anchor_comparison(literal, new, accepted)
        self.assertEqual(counters["transitions"], {
            "nonmatch_to_correct": 1, "correct_to_withheld": 1, "nonmatch_to_abstention": 1,
        })
        self.assertEqual(counters["correct_gained"], 1)
        self.assertEqual(counters["correct_lost"], 1)
        self.assertAlmostEqual(counters["delta"], 2 / 3)
        self.assertAlmostEqual(counters["delta_2"], 4 / 3)

    def test_cutoff_optimality_at_small_sample_sizes_including_ties(self):
        for size in range(1, 61):
            rows = [scored(i, (i % 13) / 13, True) for i in range(size)]
            threshold = m.calibrate(rows)["thresholds"]["first"]
            scores = [r.item.first for r in rows]
            self.assertGreaterEqual(100 * sum(s >= threshold for s in scores), 85 * size)
            self.assertLess(100 * sum(s > threshold for s in scores), 85 * size)

    def test_grouped_auroc_matches_direct_pair_count_over_all_tie_patterns(self):
        for values in product((0.1, 0.2, 0.3), repeat=4):
            rows = [scored(i, v, i < 2) for i, v in enumerate(values)]
            paired = sum((x > y) + 0.5 * (x == y) for x in values[:2] for y in values[2:]) / 4
            self.assertEqual(m.ranking(rows, "first")["auroc"], paired)

    def test_repeated_regional_reads_use_one_cluster_per_question(self):
        rows = [scored(i, 0.5 if i < 3 else 0.2, i < 3) for i in range(6)]
        rules = {"regions": ["a", "b", "c"], "test_cross_region_questions": 2}
        keys = {str(i): str(i // 3) for i in range(6)}
        choices = m.decisions([r.item for r in rows], "first", 0.4)
        actual = m.matched(rows, choices, keys, rules, PLAN)
        self.assertEqual(actual["questions"], 2)
        self.assertEqual(actual["counts"]["n"], 6)
        self.assertEqual(actual["delta"], 0.5)
        self.assertEqual(actual["ci95_question_cluster"], [0, 1])
        self.assertEqual(actual["same_answer_all_accepted"], 1)
        with self.assertRaises(ValueError):
            m.matched(rows[1:], choices, keys, rules, PLAN)

    def test_nonfinite_signals_are_rejected(self):
        item = proposal(0, 0.6)
        for field in ("first", "minimum", "agreement"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                replace(item, **{field: float("nan")})


if __name__ == "__main__":
    unittest.main()
