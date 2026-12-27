import unittest
from unittest.mock import Mock

import numpy as np

from scripts import v6_prosem as ps
from scripts import v6_translate_corpus as cut
from scripts import v6_translate_data as data


class TranslationInputs(unittest.TestCase):
    def setUp(self):
        self.rows = [ps.Example(i, "g", f"x{i // 2}", i % 2, word)
                     for i, word in enumerate(["a", "bc", "efg", "abc"])]
        self.stop = [909, 910]
        self.encode = lambda text: list(text.encode("ascii"))

    @staticmethod
    def render(prompt, text, n):
        return [1, *([data.PAD_AUDIO] * n), *text.encode("ascii"), 4]

    def test_matching_targets_are_supplied_only_on_fit_inputs(self):
        train = data.language(self.rows, self.render, self.encode, self.stop, False)
        held = data.language(self.rows, self.render, self.encode, self.stop, True)
        self.assertEqual(set(held), {"text", "audio", "group", "candidates"})
        self.assertEqual(set(train), {"text", "audio", "group", "answer"})
        np.testing.assert_array_equal(train["answer"][0, :2], [97, 909])
        np.testing.assert_array_equal(train["answer"][3], [97, 98, 99, 909])
        np.testing.assert_array_equal(train["text"], held["text"])
        self.assertTrue((held["audio"] == data.PAD_AUDIO).sum(1).tolist() == [8] * 4)
        self.assertEqual(held["candidates"].shape, (4, 4, 3))
        np.testing.assert_array_equal(held["candidates"][0], held["candidates"][1])
        self.assertEqual(held["candidates"][0, cut.assignment(self.rows)[0], 0], 97)
        self.assertFalse(np.isin(held["candidates"], self.stop).any())
        self.assertTrue((held["candidates"][:, 2:] == data.PAD).all())

    def test_rejects_special_reference_ids_and_changed_prompt(self):
        with self.assertRaises(ValueError):
            data.language(self.rows, self.render, lambda s: self.stop, self.stop, True)
        with self.assertRaises(ValueError):
            data.language(self.rows, lambda a, b, c: [2, 3], self.encode, self.stop, True)
        with self.assertRaises(ValueError):
            data.language(self.rows, Mock(return_value=[1, data.PAD_AUDIO]),
                          self.encode, self.stop, False)

    def test_capacity_and_packed_fields_have_separate_digests(self):
        source = {"text": np.array([1]), "audio": np.array([2]), "group": np.array([0]),
                  "answer": np.array([5]), "small": np.zeros((1, 8, 320), "f"),
                  "pq": np.zeros((1, 8, 8), "u1"), "contour": np.zeros((1, 8, 10), "f"),
                  "continued": np.zeros((1, 8, 384), "f"), "wide": np.zeros((1, 8, 768), "f")}
        self.assertEqual(set(data.features(source, "bytes")), {"pq", "contour"})
        self.assertEqual(set(data.features(source, "capacity")), {"small", "continued", "wide"})
        with self.assertRaises(ValueError):
            data.features(source | {"wide": source["continued"]}, "capacity")
        with self.assertRaises(ValueError):
            data.features(source | {"pq": source["pq"].astype(float)}, "bytes")
