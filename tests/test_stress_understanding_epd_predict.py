import json
import unittest

from scripts.stress_understanding_epd_predict import (
    bank,
    blind_record,
    measured_inputs,
    read_input,
    reindex,
)
from scripts.stress_understanding_source import encode


def entry(key, ids):
    words = ["I", "bought", "fresh", "bread"]
    return {
        "id": key,
        "timing": "tick_ctc",
        "peak": ids.index(max(ids)) if any(ids) else None,
        "gap": 0,
        "gate": False,
        "words": [{"text": w, "focus_id": v} for w, v in zip(words, ids, strict=True)],
    }


class BlindChecks(unittest.TestCase):
    def setUp(self):
        self.query = (
            ("I", "bought", "fresh", "bread"),
            ("but returned stale bread", "but returned fresh rolls"),
        )
        self.a = {**entry("a", [0, 2, 250, 4]), "gap": 246, "gate": True}
        self.b = {**entry("b", [23, 4, 38, 244]), "gap": 206}

    def test_rejects_gate_peak_or_gap_disagreement(self):
        self.assertEqual(read_input(self.a).codes, (None, 2, 250, 4))
        self.assertEqual(read_input(self.b).focus, (3,))
        for change in ({"gap": 245}, {"gate": False}, {"peak": 1}, {"peak": None}, {"timing": "unmarked"}):
            with self.assertRaises(ValueError):
                read_input({**self.a, **change})
        self.assertEqual(read_input(entry("c", [0] * 4)).eligible, ())
        self.assertEqual(read_input(entry("c", [2, 2, 3, 3])).focus, (2, 3))

    def test_incomplete_or_duplicate_delivery(self):
        keys = {"a": self.query, "b": self.query}
        for data in ([self.a], [self.a, self.a], [self.a, self.b, {**self.b, "id": "c"}]):
            with self.assertRaises(ValueError):
                measured_inputs(keys, encode(data))
        good, counts = measured_inputs(keys, encode([self.a, self.b]))
        self.assertEqual(counts, {"tick_ctc": 2})
        self.assertEqual(list(good), list(keys))

    def test_does_not_promote_missing_or_ambiguous_peaks(self):
        a = read_input(self.a)
        moved, errors, n = reindex(a, ("I", "bought", "bread"))
        self.assertEqual((errors, n), (1, 3))
        self.assertEqual(moved.focus, ())
        self.assertEqual(moved.codes, (None, 2, 4))
        rep, _, _ = reindex(a, ("I", "bought", "fresh", "fresh", "bread"))
        self.assertEqual(rep.codes, (None, 2, None, None, 4))

    def test_precomputes_each_binary_mask_once_for_repeated_prompt(self):
        blob = bank({"a": self.query, "b": self.query}, None)
        self.assertEqual(len(blob.splitlines()), 1)
        card = json.loads(blob)
        self.assertEqual(len(card["binary_predictions"]), 16)
        self.assertEqual(card["binary_predictions"][4]["contrast"], 0)
        self.assertEqual(card["binary_predictions"][8]["contrast"], 1)
        self.assertEqual(set(card), {"key", "orders", "binary_predictions"})

    def test_label_free_predictions_and_opposite_control(self):
        a, b = read_input(self.a), read_input(self.b)
        x, _ = blind_record("a", self.query, a, b, None)
        y, _ = blind_record("b", self.query, b, a, None)
        self.assertEqual(x["transcript"], y["transcript"])
        self.assertEqual(x["pred"]["other"], y["pred"]["contrast"])
        self.assertEqual(y["pred"]["other"], x["pred"]["contrast"])
        self.assertNotEqual(x["pred"]["contrast"], y["pred"]["contrast"])
        self.assertNotIn("label", x)
        self.assertNotIn("actor", x)
