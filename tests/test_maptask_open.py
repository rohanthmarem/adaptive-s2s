import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import maptask_open as op
from scripts.maptask_probe import Row, design


class OpenSetFit(unittest.TestCase):
    def setUp(self):
        self.rows = [Row(str(i), "g", 3100 + i, "yes", y) for i, y in enumerate([0, 1, 0, 1, None, None])]
        self.train = np.arange(len(self.rows))

    def test_every_non_target_act_supplies_a_real_negative(self):
        expected = {
            "request": [0, 1, 0, 1, 0, 0],
            "acknowledge": [1, 0, 1, 0, 0, 0],
            "scope": [1, 1, 1, 1, 0, 0],
            "choice": [0, 1, 0, 1],
        }
        for mode, truth in expected.items():
            idx, y, w = op.outcomes(self.rows, self.train, set(), mode)
            self.assertEqual(y.tolist(), truth)
            self.assertAlmostEqual(w.sum(), len(idx))
            self.assertAlmostEqual(w[y == 1].sum(), len(idx) / 2)

    def test_pair_importance_does_not_change_total_class_mass(self):
        _, labels, weights = op.outcomes(self.rows, self.train, {"0", "1"}, "paired")
        np.testing.assert_allclose(weights, [1.35, 1.35, 0.65, 0.65])
        self.assertAlmostEqual(weights[labels == 0].sum(), 2)
        with self.assertRaises(ValueError):
            op.outcomes(self.rows, self.train, set(), "paired")

    def test_group_disjoint_training_and_matched_weights(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(op, "WORK", Path(folder)):
            path = Path(folder) / "train" / "metadata.jsonl"
            path.parent.mkdir()
            rows = [
                {"id": r.id, "speaker": "a" if i < 2 else "b", "group": "q2n" if i < 2 else "q4e"}
                for i, r in enumerate(self.rows)
            ]
            path.write_text("\n".join(map(json.dumps, rows)))
            train, hold, pairs = op.group_indices(self.rows, 2)
            self.assertEqual(train.tolist(), [2, 3, 4, 5])
            self.assertEqual(hold.tolist(), [0, 1])
            self.assertEqual(pairs, {"2", "3"})
            rows[-1]["speaker"] = "a"
            path.write_text("\n".join(map(json.dumps, rows)))
            with self.assertRaisesRegex(ValueError, "group"):
                op.group_indices(self.rows, 2)

    def test_checkpoint_round_trip_and_unknown_input(self):
        sparse, vocab = design(self.rows, "text")
        coef = np.arange(sparse.shape[1] + 3, dtype=np.float64)
        dense = np.ones((len(self.rows), 2), dtype=np.float32)
        params = np.zeros(2), np.ones(2)
        state = op.restore(op.checkpoint(coef, vocab, params))
        original = op.infer(self.rows, self.train, "text", dense, (coef, vocab, params))
        self.assertEqual(op.infer(self.rows, self.train, "text", dense, state), original)
        with self.assertRaises(ValueError):
            op.restore(op.checkpoint(coef[:-1], vocab, params))
        with self.assertRaises(ValueError):
            op.partition("test")
        with self.assertRaises(ValueError):
            op.file_prefix("text", 2, "request")
        self.assertEqual(len(set(op.jobs())), 56)
