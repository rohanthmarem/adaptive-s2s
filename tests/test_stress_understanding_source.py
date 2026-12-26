import io
import unittest
import wave
from dataclasses import replace

from scripts.stress_understanding_source import (
    Question,
    apple_positions,
    check_wave,
    counterparts,
    validate,
)


class SourceTests(unittest.TestCase):
    def test_release_validation(self):
        row = {
            "transcription": "Go north then north again.",
            "possible_answers": ["First direction.", "Second direction."],
            "label": 0,
            "stress_pattern": {"binary": [0, 0, 0, 1, 0], "indices": [3]},
        }
        self.assertEqual(validate(row)["positions"], [3])
        for change in (
            {"transcription": "Go north then *north* again."},
            {"label": True},
            {"possible_answers": ["One", "Two", "Three"]},
            {"possible_answers": ["One", "One"]},
            {"stress_pattern": {"binary": [0, 0, 0, 1, 0], "indices": [1]}},
        ):
            with self.assertRaises(ValueError):
                validate(row | change)

    def test_malformed_pcm(self):
        data = io.BytesIO()
        with wave.open(data, "wb") as f:
            f.setparams((1, 2, 48000, 0, "NONE", ""))
            f.writeframes(b"\x00" * 20)
        check_wave(data.getvalue())
        with self.assertRaises(ValueError):
            check_wave(data.getvalue()[:-2])

    def test_same_words_and_options_opposite_labels(self):
        a = Question("a", "Jules brought two cameras.", ("Person", "Amount"), 0, (0,))
        b = replace(a, id="b", options=a.options[::-1], positions=(2,))
        self.assertEqual(counterparts([a, b]), {"a": "b", "b": "a"})
        for c in (
            replace(b, label=1),
            replace(b, text="Mia brought two cameras."),
            replace(b, positions=(0,)),
            replace(b, options=("Amount", "Agent")),
        ):
            self.assertEqual(counterparts([a, c]), {})
        self.assertEqual(counterparts([a, b, replace(a, id="c")]), {})

    def test_markup_tracks_repeated_occurrences_and_spans(self):
        text = "Go north then north again."
        self.assertEqual(apple_positions(text, "Go north then *NORTH AGAIN*."), (3, 4))
        self.assertEqual(apple_positions(text, "Go *north* then *north* again."), (1, 3))
        with self.assertRaises(ValueError):
            apple_positions(text, "Go *south* then north again.")
        with self.assertRaises(ValueError):
            apple_positions(text, "Go *north then north again.")
