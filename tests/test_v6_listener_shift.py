import unittest
from types import SimpleNamespace

import numpy as np

from scripts import v6_listener_shift as shift


class ShiftArchive(unittest.TestCase):
    def test_speaker_inventory_uses_no_ballots(self):
        roster = ["a0", "b0", "b1", "a1", "c0", "a2"]
        rules = {"n": 6, "actors": 3}

        def actor(x):
            return SimpleNamespace(actor=x[0])

        np.testing.assert_array_equal(shift.sections(roster, actor, rules), [0, 1, 1, 0, 2, 0])
        for wrong in [roster[:-1], roster[:-1] + ["b0"], roster[:4] + ["a3", "a4"]]:
            with self.assertRaises(ValueError):
                shift.sections(wrong, actor, rules)

    def test_source_equal_corpus_weighting_after_class_merge(self):
        x = np.zeros((6, 8))
        x[0, 0] = 6
        x[1, 6] = np.log(3)
        parts = {k: {"where": np.asarray(v)} for k, v in enumerate([[0], [1, 2], [5, 3, 4]])}
        anchor = shift.development(x, parts)
        self.assertAlmostEqual(anchor[0], 2)
        self.assertAlmostEqual(anchor[4], np.log(2) * 7 / 6)
        parts[2]["where"][0] = 1
        with self.assertRaises(ValueError):
            shift.development(x, parts)

    def test_changed_missing_repeated_or_wrong_model(self):
        row = ("dataset", "arm", "model", np.zeros((4, 7)), {}, {"anchor": "locked"})
        expected = {"dataset/model": row[-1]}
        self.assertEqual(len(list(shift.sealed([row], expected))), 1)
        for rows in [[], [row, row], [(*row[:-1], {"anchor": "changed"})], [("else", *row[1:])]]:
            with self.assertRaises(ValueError):
                list(shift.sealed(rows, expected))

    def test_fingerprint_tracks_order_not_storage(self):
        x = np.eye(7, dtype=np.float32)
        self.assertEqual(shift.fingerprint(x), shift.fingerprint(x.astype(np.float64)))
        self.assertNotEqual(shift.fingerprint(x), shift.fingerprint(x[::-1]))
