import unittest
from types import SimpleNamespace

import numpy as np

from scripts import v6_decoder_scale as scale


class TokenAlignment(unittest.TestCase):
    def setUp(self):
        self.left = SimpleNamespace(convert_ids_to_tokens=lambda i: str(i))
        self.source = {
            "audio": np.array([[3, 4, 4, 1], [3, 4, 1, 0]]),
            "fixed_audio": np.array([[3, 4, 1], [3, 4, 1]]),
            "text": np.array([[3, 1], [3, 1]]),
            "pairs": np.array([[0, 1]]),
            "target": np.array([[12, 13], [14, 13]]),
        }

    def test_equivalence_includes_outputs_and_padding(self):
        used = scale.ids(self.source, 15)
        self.assertEqual(used, {0, 1, 3, 4, 12, 13, 14})
        self.assertEqual(len(scale.same_pieces(self.left, self.left, used)), 64)

    def test_counts_rendered_deltas_even_when_tokenizers_agree(self):
        other = self.source | {"audio": np.array([[3, 4, 4, 2], [3, 4, 1, 0]])}
        summary = scale.compare(self.source, other)
        self.assertEqual(summary["audio"], {"rows": 2, "changed": 1})
        self.assertNotIn("pairs", summary)

    def test_one_candidate_changes_its_row_only(self):
        source = {"candidates": np.arange(48).reshape(4, 3, 4)}
        other = {"candidates": source["candidates"].copy()}
        other["candidates"][1, :2, :2] = 8
        self.assertEqual(scale.compare(source, other)["candidates"]["changed"], 1)

    def test_rejects_unknown_ids_even_when_both_vocabularies_agree(self):
        bad = SimpleNamespace(convert_ids_to_tokens=lambda i: None)
        with self.assertRaises(ValueError):
            scale.same_pieces(bad, bad, {3})
        with self.assertRaises(ValueError):
            scale.same_pieces(
                self.left, SimpleNamespace(convert_ids_to_tokens=lambda i: str(i + 1)), {3}
            )

    def test_duplicate_vocabulary_strings_are_not_a_bijection(self):
        bad = SimpleNamespace(convert_ids_to_tokens=lambda i: "same")
        with self.assertRaises(ValueError):
            scale.same_pieces(bad, bad, {1, 2})

    def test_guard_range_dtype_and_field_changes(self):
        for bad in (np.array([[-1]]), np.array([[15]]), np.array([[1.0]]), np.empty((2, 0), int)):
            with self.assertRaises(ValueError):
                scale.ids({"audio": bad}, 15)
        for field in ("text", "pairs", "target"):
            with self.assertRaises(ValueError):
                scale.compare(self.source, self.source | {field: np.ones((2, 2), int)[:, 0:1]})
        with self.assertRaises(ValueError):
            scale.compare(self.source, {"audio": self.source["audio"]})

    def test_reject_pairing_drift(self):
        with self.assertRaises(ValueError):
            scale.compare(self.source, self.source | {"pairs": np.array([[1, 0]])})

    def test_base_protocol_is_pinned(self):
        self.assertEqual(scale.base()["design"], scale.PLAN["base"]["reply_plan"])
        self.assertEqual(scale.PLAN["backbone"]["embedding_dimension"], 4096)
