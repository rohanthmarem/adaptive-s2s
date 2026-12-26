import unittest
from random import Random

from scripts.stress_understanding import (
    WordNet,
    compare,
    interpret,
    lookup,
    tokens,
    top_occurrences,
)
from scripts.stress_understanding_source import WORK, resource


class InterpretationTests(unittest.TestCase):
    def test_answer_swap_and_cue_counterfactual(self):
        words = ["Jules", "brought", "two", "cameras"]
        readings = ("It was Jules, rather than Lin.", "It was two, rather than three.")
        forward = compare(words, readings)
        reverse = compare(words, readings[::-1])
        self.assertEqual(forward.choose((0,)), 0)
        self.assertEqual(reverse.choose((0,)), 1)
        self.assertEqual(forward.choose((2,)), 1)
        self.assertEqual(reverse.choose((2,)), 0)
        self.assertIsNone(forward.choose())
        self.assertIsNone(forward.choose((0, 2)))
        self.assertIsNone(compare([], readings).choose())

    def test_literal_ablation_and_background(self):
        words = ["Lee", "packed", "two", "umbrellas"]
        readings = ("Lee packed two.", "Lee carried umbrellas.")
        self.assertIsNone(compare(words, readings, center=False).choose((0,)))
        self.assertEqual(compare(words, readings).choose((3,)), 1)
        self.assertEqual(compare(words, readings).choose((1, 2)), 0)

    def test_repeat_uses_local_context(self):
        words = ["two", "cars", "and", "two", "vans"]
        readings = ("two cars", "two vans")
        evidence = compare(words, readings)
        self.assertEqual(evidence.choose((0,)), 0)
        self.assertEqual(evidence.choose((3,)), 1)

    def test_no_hidden_case_or_stress_markup(self):
        self.assertEqual(tokens("*NORTH*"), tokens("North."))
        self.assertEqual(tokens("He’s"), tokens("he's"))
        self.assertEqual(tokens("They won’t"), ("they", "will", "not"))
        self.assertEqual(tokens("READ THIS!"), tokens("read this"))

    def test_occurrence_scores_preserve_quantization_ties(self):
        self.assertEqual(top_occurrences([2, 255, None, 255]), (1, 3))
        for row in ([], [None, None], [32, None], [70, 70], [None, 129, None]):
            self.assertEqual(top_occurrences(row), ())
        for score in (0, 256, -1, True, "100", 2.2):
            with self.assertRaises(ValueError):
                top_occurrences([1, score])

    def test_invalid_inputs(self):
        readings = ("one", "two")
        for focus in ((-1,), (2,), (0, 0), (False,)):
            with self.assertRaises(ValueError):
                compare(["one", "two"], readings).choose(focus)
        with self.assertRaises(ValueError):
            interpret(["one"], [1, 2], readings, None)
        with self.assertRaises(ValueError):
            compare("one two", readings)
        with self.assertRaises(ValueError):
            compare([], "ab")

    def test_index_boundaries(self):
        idx = b"  header\nabc n 1 0 1 0 00000001\nabd n 1 0 1 0 00000003\nxyz n 2 0 2 0 00000005 00000007"
        self.assertEqual(lookup(idx, "abc"), (1,))
        self.assertEqual(lookup(idx, "abd"), (3,))
        self.assertEqual(lookup(idx, "xyz"), (5, 7))
        for unknown in ("aaa", "zz", "zzzz", "ab", "xx", "abb", "abe"):
            self.assertEqual(lookup(idx, unknown), ())


@unittest.skipUnless(
    (WORK / "download/english-wordnet-2025.zip").exists(), "Optional dictionary not downloaded"
)
class DictionaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = WordNet(resource("english-wordnet-2025.zip"))

    def test_exact_dictionary_offsets(self):
        rng = Random(455)
        for idx in self.db.index.values():
            for _ in range(35):
                start = idx.find(b"\n", rng.randrange(len(idx) - 512)) + 1
                if idx[start : start + 1] == b" ":
                    continue
                fields = idx[start : idx.index(b"\n", start)].split()
                self.assertEqual(lookup(idx, fields[0].decode()), tuple(map(int, fields[-int(fields[2]) :])))

    def test_morphology_and_roles(self):
        self.assertEqual(self.db.affinity("took", "taken"), 4)
        self.assertEqual(self.db.affinity("saved", "save"), 4)
        self.assertGreater(self.db.affinity("quick", "fast"), 0)
        self.assertGreater(self.db.affinity("seven", "quantity"), 0)
        self.assertGreater(self.db.affinity("tomorrow", "when"), 0)
        self.assertEqual(self.db.affinity("my", "whose"), 2)

    def test_transfers_to_rephrasing_without_surface_match(self):
        words = ["You", "borrowed", "my", "pen."]
        options = ("Whose property?", "Who received it?")
        self.assertIsNone(compare(words, options).choose((2,)))
        self.assertEqual(interpret(words, [8, 12, 210, 17], options, self.db), 0)
        self.assertEqual(interpret(words, [215, 12, 8, 17], options, self.db), 1)
        self.assertEqual(interpret(words, [215, 12, 8, 17], options[::-1], self.db), 0)
        self.assertIsNone(interpret(words, [None] * 4, options, self.db))
        self.assertIsNone(interpret(words, [210, 210, 8, 17], options, self.db, gap=0))
        self.assertIsNone(interpret(words, [30, 20, 8, 17], options, self.db, gap=10))
        self.assertEqual(interpret(words, [31, 20, 8, 17], options, self.db, gap=10), 1)
