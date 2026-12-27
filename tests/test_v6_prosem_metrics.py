import unittest

import numpy as np

from scripts.v6_prosem_metrics import Panel, compare, macro_f1, response, summarize


class SameTextTests(unittest.TestCase):
    def setUp(self):
        self.y = np.array([0, 1, 2, 1, 2])
        self.groups = np.array(["c", "c", "c", "d", "d"])
        self.predicates = np.array(["x", "x", "x", "y", "y"])
        self.panel = Panel(self.y, self.groups, self.predicates, np.array([4, 8, 12, 8, 8]))
        self.logits = np.eye(7, dtype="f")[self.y]

    def test_pooled_macro_includes_missed_and_missing_classes(self):
        self.assertAlmostEqual(macro_f1(self.y, self.y), 3 / 7)
        self.assertAlmostEqual(macro_f1(self.y, np.zeros_like(self.y)), (1/3) / 7)

    def test_identical_prompt_predictions_never_solve_both(self):
        constant = self.logits[[0, 0, 0, 4, 4]]
        result = summarize(self.panel, constant)
        self.assertEqual(result["pairs"], 4)
        self.assertEqual(result["both"], 0)
        self.assertEqual(result["ordered"], 0.5)
        self.assertEqual(result["all_readings"], 0)
        self.assertEqual(result["wh_yn"]["n"], 2)
        self.assertEqual(result["within_tick"]["n"], 3)
        self.assertEqual(result["exchange"], 0)

    def test_no_candidate_mask_used_for_primary(self):
        logits = self.logits.copy()
        logits[:, 6] = 3
        result = summarize(self.panel, logits)
        self.assertEqual(result["both"], 0)
        self.assertEqual(result["ordered"], 1)
        self.assertEqual(result["conditional"], 1)

    def test_inverse_and_same_text_exchange(self):
        result = summarize(self.panel, self.logits[[0, 2, 1, 4, 3]])
        self.assertEqual(result["both"], 0)
        self.assertEqual(result["exchange"], 2)
        self.assertEqual(result["wh_yn"]["ordered"], 0)
        self.assertEqual(result["hits"], 1)
        self.assertEqual(result["share_utterances"], 0.2)
        self.assertEqual(result["order_equal_script"], 1/3)

    def test_matched_resample_is_by_predicate_across_readers(self):
        reflected = Panel(
            self.y, self.groups, self.predicates, np.array([4, 8, 12, 8, 8])
        )
        stacked = Panel.merge([self.panel, reflected])
        logits = np.vstack([self.logits, self.logits])
        self.assertEqual(len(stacked.i), 8)
        self.assertEqual(len(set(stacked.predicates)), 2)
        result = compare(stacked, logits, logits, replicates=19)
        self.assertEqual(result["both"]["ci95"], [0, 0])
        self.assertEqual(result["ordered"]["ci95"], [0, 0])
        result = compare(stacked, logits, None, replicates=19)
        self.assertEqual(result["both"]["ci95"], [1, 1])
        self.assertEqual(result["both"]["wins"], 8)
        self.assertEqual(result["both"]["losses"], 0)
        self.assertEqual(result["both"]["clusters"], 2)

    def test_unseen_choice_transfer_needs_correct_reversal(self):
        answers = np.zeros((len(self.y), 2, 2))
        answers[self.y == 1] = [[0, 5], [5, 0]]
        answers[self.y == 2] = [[5, 0], [0, 5]]
        result = response(self.panel, answers)
        self.assertEqual(result["pairs"], 2)
        self.assertEqual(result["both_orders_correct"], 2)
        self.assertEqual(result["both_orders_swapped"], 0)
        result = response(self.panel, answers[:, ::-1])
        self.assertEqual(result["both_orders_correct"], 0)
        self.assertEqual(result["both_orders_swapped"], 2)

    def test_malformed_pairs_fail_closed(self):
        for labels, groups in [
            ([0, 1, 2, 1, 1], self.groups),
            (self.y, ["a", "a", "b", "c", "c"]),
            (self.y, ["a", "b", "b", "a", "a"]),
            ([0, 1, 2, 3, 7], self.groups),
        ]:
            with self.assertRaises(ValueError):
                Panel(np.array(labels), np.array(groups), self.predicates, np.zeros(5, int) + 4)
        with self.assertRaises(ValueError):
            summarize(self.panel, np.zeros((5, 6)))
        with self.assertRaises(ValueError):
            summarize(self.panel, np.full((5, 7), np.inf))
