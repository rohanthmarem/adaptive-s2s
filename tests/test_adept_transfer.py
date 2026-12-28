import unittest

from scripts.adept_contrast import profiles
from scripts.adept_guard import START, STOP, enforce
from scripts.adept_inventory import Reading, Wave
from scripts.adept_score import CONDITIONS, bank, evaluate, predict


class Transfer(unittest.TestCase):
    def setUp(self):
        text = "silver clouds greet golden rivers"
        self.rows = [Reading("ad00", "tonicity", "sample", name, text, Wave(raw, 44100, 1, 16, 1))
                     for name, raw in (("left", b"one1"), ("right", b"two2"))]
        self.families = {(r.topic, r.label, r.stem): "group" for r in self.rows}
        self.prompts = {"group": {"sample": {
            "left": "green clouds greet golden rivers", "right": "silver clouds greet amber rivers",
        }}}
        self.source = {}
        spans = [(i / 5, (i + 1) / 5) for i in range(5)]
        for row, cue in zip(self.rows, ((255, 50, 70, 1, 20), (1, 50, 70, 255, 20))):
            views = profiles(text.split(), spans, [[0.] * 42] * 52, cue, (50,) * 5)
            item = {"words": text.split(), "views": views}
            self.source[row.wave.key] = {"conditions": dict.fromkeys(CONDITIONS, item)}

    def evaluate(self):
        options, pairs, _ = bank(self.rows, self.families, self.prompts)
        predictions = {k: predict(r, options[k]) for k, r in self.source.items()}
        return evaluate(pairs, self.source, predictions, options)

    def test_paired_closure(self):
        score = self.evaluate()
        report = score["primary"]["all"]["methods"]
        self.assertEqual(report["learned"]["both_correct"], 1)
        self.assertEqual(report["constant"]["both_correct"], 0)
        self.assertEqual(report["first"]["both_correct"], 0)
        self.assertGreater(score["localization"]["delta"], 0)
        self.rows.reverse()
        self.assertEqual(self.evaluate(), score)

    def test_missing_options_do_not_remove_pair(self):
        self.prompts["group"]["sample"].pop("left")
        outcome = self.evaluate()
        self.assertEqual(outcome["missing_options"], 1)
        self.assertEqual(outcome["primary"]["all"]["pairs"], 1)
        self.assertEqual(outcome["localization"]["delta"], 0)

    def test_incomplete_inputs(self):
        self.source.pop(self.rows[0].wave.key)
        with self.assertRaisesRegex(ValueError, "key_join"):
            self.evaluate()

    def test_window(self):
        enforce(START, True, 9, 1, 0, 0, 760)
        for case in ((STOP, True, 9, 1, 0, 0, 760), (START, False, 9, 1, 0, 0, 761),
                     (START, False, 9, 1, .01, 0, 0), (START, True, 8.9, 1, 0, 0, 0)):
            with self.assertRaises(ValueError):
                enforce(*case)
