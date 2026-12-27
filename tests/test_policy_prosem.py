import math
import unittest

from scripts.policy_prosem import ARMS, LABELS, output_path, score_intents, score_readers
from scripts.policy_prosem_run import load_panel, transfer


def row(winner, runner=None):
    values = [0.] * 7
    values[winner] = 3.
    if runner is not None:
        values[runner] = 1.
    return values


def sample(logits):
    keys = ["i", "j"]
    return keys, [1, 2], ["same", "same"], keys, logits


class IntentMetrics(unittest.TestCase):
    def test_exact_class_mapping_and_unrestricted_pair_choices(self):
        self.assertEqual(LABELS, ("s", "yn", "wh", "rq", "c", "r", "rc"))
        outcome = score_intents(*sample([row(0, 1), row(4, 2)]))
        self.assertEqual(outcome["accuracy"], 0)
        self.assertEqual(outcome["both_correct"], 0)
        self.assertEqual(outcome["conditional_both_correct"], 1)
        self.assertEqual(outcome["concordance"], 1)
        self.assertEqual(outcome["intent_pairs"]["yn_wh"]["pairs"], 1)

    def test_identical_scores_get_half_order_and_strict_ties_fail(self):
        outcome = score_intents(*sample([[0.] * 7] * 2))
        self.assertEqual(outcome["ties"], 1)
        self.assertEqual(outcome["concordance"], .5)
        self.assertEqual(outcome["conditional_both_correct"], 0)
        self.assertEqual(outcome["classes"]["s"]["predicted"], 2)
        self.assertEqual(outcome["both_correct"], 0)

    def test_changing_the_order_of_the_two_alternatives_does_not_change_the_score(self):
        keys = ["i", "j", "k"]
        labels = [3, 1, 6]
        groups = ["x"] * 3
        scores = [row(label) for label in labels]
        fields = [keys, labels, groups, keys, scores]
        measure = score_intents(*fields, lengths=[4, 8, 16])
        self.assertEqual(measure["pairs"], 3)
        self.assertEqual(measure["both_correct"], 3)
        self.assertEqual(measure["within_tick"]["pairs"], 1)
        self.assertEqual(measure["script_exact"], 1)
        self.assertEqual(measure["macro_f1"], 3 / 7)
        self.assertEqual(measure, score_intents(*(x[::-1] for x in fields), lengths=[16, 8, 4]))

    def test_script_weight_differs_from_pair_weight_for_groups_of_unequal_size(self):
        keys = list("abcdef")
        labels = [1, 2, 0, 1, 2, 3]
        scores = [row(2), row(1), *(row(i) for i in range(4))]
        outcome = score_intents(keys, labels, ["x", "x"] + ["y"] * 4, keys, scores)
        self.assertEqual(outcome["pairs"], 7)
        self.assertEqual(outcome["concordance"], 6 / 7)
        self.assertEqual(outcome["script_macro_concordance"], .5)
        self.assertEqual(outcome["script_macro_both"], .5)
        self.assertEqual(outcome["script_exact"], .5)
        self.assertEqual(outcome["exchanged_both_correct"], 1)
        self.assertEqual(outcome["delta_vs_exchange"], 5 / 7)

    def test_overlapping_text_across_speakers_does_not_make_cross_speaker_pairs(self):
        panels = {"FEMALE": sample([row(1), row(2)]), "MALE": sample([row(2), row(1)])}
        counts = score_readers(panels, lengths={"FEMALE": [12, 16], "MALE": [12, 24]})
        self.assertEqual(counts["pooled"]["pairs"], 2)
        self.assertEqual(counts["pooled"]["concordance"], .5)
        self.assertEqual(counts["pooled"]["within_tick"]["both_correct"], 1)
        self.assertEqual(counts["speakers"]["MALE"]["delta_vs_exchange"], -1)

    def test_wrong_keys_hidden_candidates_partial_and_nonfinite_rows_are_rejected(self):
        example = sample([row(1), row(2)])
        cases = [
            (0, ["j", "i"]), (1, [0, 0]), (1, [False, 2]), (1, [1, 7]),
            (2, ["x", "y"]), (3, ["i", "i"]), (4, [[1, 2], [1, 2]]),
            (4, [row(1), [math.nan] * 7]), (4, [row(1)]),
        ]
        for field, change in cases:
            with self.subTest(field=field, value=change), self.assertRaises(ValueError):
                altered = list(example)
                altered[field] = change
                score_intents(*altered)
        with self.assertRaises(ValueError):
            score_intents(*example, lengths=[5, 20])

    def test_held_access_requires_explicit_release_before_lookup(self):
        with self.assertRaisesRegex(ValueError, "No access"):
            load_panel("FEMALE", "test", {})
        with self.assertRaisesRegex(ValueError, "explicit release"):
            transfer({}, released=False)
        self.assertEqual(len(ARMS), 6)
        self.assertEqual(output_path("FEMALE", "test", "selected").name, "FEMALE_test.npz")
        self.assertEqual(output_path("MALE", "dev", "no_pitch").name, "MALE_dev_no_pitch.npz")
        with self.assertRaises(ValueError):
            output_path("unknown", "test", "selected")
