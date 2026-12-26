import unittest
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix

from scripts import mapaction_design as features
from scripts.mapaction_model import fit, predict


class Controls(unittest.TestCase):
    def test_hidden_metadata_cannot_enter_dense_features(self):
        current = {"role": "g", "frames": 9600, "text": "same words"}
        row = {
            **current,
            "speaker": "a",
            "map": "secret",
            "dialogue": "a",
            "act": "align",
            "next_reply": 0,
            "overlap_frames": 1600,
        }
        self.assertEqual(features.basic(row, True, True), features.basic(current, True, True))
        self.assertEqual(
            features.basic(row, False, True), features.basic({**current, "text": "another"}, False, True)
        )
        self.assertEqual(
            features.basic(row, True, False), features.basic({**current, "frames": 12000}, True, False)
        )

    def test_audio_swaps_and_reversal_leave_current_duration_intact(self):
        raw = np.arange(36, dtype=np.float32).reshape(3, 12)
        original = raw.copy()
        swapped = features.change(raw, 2, "ticks", {"ticks": [2, 0, 1]})
        np.testing.assert_array_equal(swapped[:, :2], raw[:, :2])
        np.testing.assert_array_equal(swapped[:, 2:], raw[[2, 0, 1], 2:])
        reverse = features.change(raw, 2, "reversed", {})
        signs = [1] * 6 + [-1, -1, 1, 1, -1, -1]
        np.testing.assert_array_equal(reverse, raw * signs)
        np.testing.assert_array_equal(features.change(reverse, 2, "reversed", {}), original)
        np.testing.assert_array_equal(raw, original)
        np.testing.assert_array_equal(features.change(raw, 2, "history_exact", {}), raw)

    def test_training_counts_ignore_the_held_fold(self):
        matrix = csr_matrix(np.array([[1, 1, 0]] * 7 + [[1, 0, 0]] + [[1, 1, 1]] * 100, np.float32))
        with patch.object(features, "event_matrix", return_value=matrix):
            active = features.columns("words", np.arange(8))
            self.assertEqual(set(active), {"current"})
            np.testing.assert_array_equal(active["current"], [0])
        for token in ("now", "last", "length"):
            self.assertFalse(features.legal_gap(f"gap other {token} word"))
        self.assertTrue(features.legal_gap("gap same role g"))

    def test_synthetic_reproducibility_and_no_sparse_inputs(self):
        rows = [
            {
                "speaker": str(i // 2),
                "id": str(i),
                "frames": 3000 + i,
                "role": "g",
                "text": "same",
                "target": i % 2,
                "act": "check" if i % 2 else "acknowledge",
                "next_reply": None,
            }
            for i in range(24)
        ]
        x = np.array([[1 if i % 2 else -1, 0] for i in range(len(rows))], np.float32)
        z = csr_matrix((len(rows), 0), dtype=np.float32)
        for mode in ("joint", "direct", "shuffled"):
            a, loss = fit(x, z, rows, mode, 17)
            b, again = fit(x, z, rows, mode, 17)
            np.testing.assert_array_equal(predict(a, x, z), predict(b, x, z))
            self.assertEqual(loss, again)
            if mode != "shuffled":
                self.assertLess(loss[-1], loss[0])
