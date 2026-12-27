from __future__ import annotations

import itertools
import sys
import unittest
from dataclasses import replace
from functools import cache
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import decode_word_note_align as align

from adaptive_s2s.types import Transcript, Word


def associations(a, b):
    @cache
    def paths(i, j):
        if i == len(a) or j == len(b):
            return len(a) + len(b) - i - j, [frozenset()]
        match = a[i] == b[j]
        diag, links = paths(i + 1, j + 1)
        options = [(diag + int(not match), [s | {(i, j)} if match else s for s in links])]
        for x, y in ((i + 1, j), (i, j + 1)):
            cost, links = paths(x, y)
            options.append((1 + cost, links))
        best = min(cost for cost, _ in options)
        return best, [s for cost, links in options if cost == best for s in links]

    cost, all_paths = paths(0, 0)
    return cost, frozenset.intersection(*all_paths), frozenset.union(*all_paths)


class Pairing(unittest.TestCase):
    def test_all_optimal_paths_instead_of_first_backtrace(self):
        sequences = [s for n in range(4) for s in itertools.product(("a", "b"), repeat=n)]
        for a, b in itertools.product(sequences, repeat=2):
            cost, forced, possible = associations(a, b)
            result = align.match(a, b)
            self.assertEqual(result.distance, cost)
            self.assertEqual(set(result.pairs), forced)
            for axis, labels in enumerate((result.reference, result.observed)):
                self.assertEqual(
                    {i for i, v in enumerate(labels) if v == "ambiguous"},
                    {p[axis] for p in possible - forced},
                )

    def test_unsupported_surfaces_never_match(self):
        result = align.match(
            ["‘Don’t!’", "10", "before", "ice-cream", "."], ["don't", "10", "before", "ice-cream", "."]
        )
        self.assertEqual(result.pairs, ((0, 0), (2, 2)))
        self.assertEqual(result.reference.count("unsupported"), 3)

    def test_missing_word_and_repetition_are_distinguished(self):
        result = align.match(["a", "the", "the", "book", "later"], ["a", "the", "book"])
        self.assertEqual(result.reference, ("matched", "ambiguous", "ambiguous", "matched", "unmatched"))
        self.assertEqual(result.observed, ("matched", "ambiguous", "matched"))


class Alignment(unittest.TestCase):
    def setUp(self):
        self.wave = np.arange(5200, dtype="float32")
        self.scores = np.arange(16 * 29).reshape(16, -1)
        self.spoken = Transcript("Go!", [Word("Go!", 0.0, 0.2, 0.625)], model="base.en")

    def test_anchored_on_recording_grid_not_relative_chunk_grid(self):
        part = self.wave[175:4423]
        with patch.object(align, "intervals", return_value=[(0.02, 0.2)]) as forced:
            result = align.anchored(self.wave, self.scores, part, self.spoken)
        frames, words, duration = forced.call_args.args
        self.assertTrue(np.array_equal(frames, self.scores[1:13]))
        self.assertEqual(words, ["Go!"])
        self.assertAlmostEqual(duration, (4423 - 320) / 16000)
        self.assertAlmostEqual(result.words[0].start, 0.02 + 145 / 16000)
        self.assertAlmostEqual(result.words[0].end, 0.2 + 145 / 16000)
        align.check(self.spoken, result)
        self.assertEqual(self.spoken.words[0].start, 0)

    def test_infeasible_segment_uses_existing_word_times(self):
        with patch.object(align, "intervals", return_value=None):
            self.assertIs(align.anchored(self.wave, self.scores, self.wave, self.spoken), self.spoken)
        with self.assertRaises(ValueError):
            align.anchored(self.wave, self.scores, self.wave.copy(), self.spoken)

    def test_surface_probability_and_order_protected(self):
        for change in [{"text": "go"}, {"prob": 0.62}, {"start": -1}, {"end": float("nan")}]:
            proposed = replace(self.spoken, words=[replace(self.spoken.words[0], **change)])
            with self.assertRaises(ValueError):
                align.check(self.spoken, proposed)
        with self.assertRaises(ValueError):
            align.check(self.spoken, replace(self.spoken, text="GO!"))


if __name__ == "__main__":
    unittest.main()
