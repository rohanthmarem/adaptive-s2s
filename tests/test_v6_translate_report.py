import unittest

import numpy as np

from scripts import v6_translate_report as report


def prediction():
    return {
        "generated": np.array([[11, 13, 0], [14, 13, 0], [21, 22, 23]], "i"),
        "lengths": np.array([2, 2, 3], "i"),
        "logp": np.array([[-.1, -.7, 0, 0], [-.4, -.3, 0, 0], [-.5, -.5, -.5, 0]]),
    }


def validate(data):
    report.validate(data, np.array([2, 2, 3]), 0, [13, 17], 3)


class LedgerChecks(unittest.TestCase):
    def test_short_answers_must_end_with_a_single_valid_stop_and_padding(self):
        data = prediction()
        validate(data)
        for row in ([11, 12, 0], [13, 13, 0], [11, 13, 9], [-1, 13, 0]):
            values = prediction()
            values["generated"][0] = row
            with self.assertRaises(ValueError):
                validate(values)
        with self.assertRaises(ValueError):
            validate(data | {"lengths": np.array([2, 2, 0])})

    def test_omitted_invalid_and_phantom_options_are_rejected(self):
        for scores in ([-1, -2, -3, -4], [-1, np.nan, 0, 0], [-1, 1, 0, 0]):
            data = prediction()
            data["logp"][0] = scores
            with self.assertRaises(ValueError):
                validate(data)
        with self.assertRaises(ValueError):
            validate(prediction() | {"label": np.arange(3)})

    def test_stops_are_removed_but_the_generated_last_word_at_limit_is_retained(self):
        decoded, limited = report.translations(prediction(), lambda x: " ".join(map(str, x)), [13, 17])
        self.assertEqual(decoded, ["11", "14", "21 22 23"])
        self.assertEqual(limited, [False, False, True])

    def test_control_inputs_must_be_invariant_to_recording(self):
        with self.assertRaises(ValueError):
            report.invariant(prediction(), np.array([0, 0, 1]))
        report.invariant({k: x[[0, 0, 2]] for k, x in prediction().items()}, np.array([0, 0, 1]))

    def test_earliest_minimum_of_mean_dev_loss_wins(self):
        valid = np.array([[1., 4.], [2., 2.], [0., 4.]])
        self.assertEqual(report.choose(valid, 2), (2, 2.))
        for bad in (valid[:2], valid * np.nan, -valid):
            with self.assertRaises(ValueError):
                report.choose(bad, 2)

    def test_each_reader_contributes_all_rows_with_correct_shared_word_denominator(self):
        def block(n, recall):
            return {
                "free": {"shared_rows": n, "shared_recall": recall, "global": 3, "mean_chrf": .5},
                "likelihood": {"global": 7}, "phrases": 13, "pairs": 14, "rows": 32,
            }
        combined = report.combine([block(0, None), block(7, .25)])
        self.assertEqual(combined["free"]["shared_recall"], .25)
        self.assertEqual(combined["free"]["mean_chrf"], .5)
        self.assertEqual(combined["free"]["global"], 6)
        self.assertEqual(combined["likelihood"]["global"], 14)
        self.assertEqual(combined["rows"], 64)
