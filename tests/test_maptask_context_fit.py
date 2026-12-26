import unittest

import numpy as np
from scipy.sparse import csr_matrix

from scripts.maptask_context_cache import events
from scripts.maptask_context_fit import fit, matrix, objective, predict


class ContextFit(unittest.TestCase):
    def test_gender_and_dialogue_ids_cannot_enter_features(self):
        row = {
            "text": "yes please",
            "role": "f",
            "dialogue": "secret",
            "speaker": "secret",
            "map": "secret",
            "act": "secret",
            "next_act": "secret",
        }
        history = {
            k: {"gap": 8, "silence": 4, "span": 3, "text": "are you there", "occupancy": [0, 4, 0]}
            for k in ("self", "partner")
        }
        public = {"text": row["text"], "role": row["role"]}
        for block in ("current", "gaps", "history"):
            self.assertEqual(set(events(row, history, block)), set(events(public, history, block)))
        self.assertFalse(any("there" in k for k in events(row, history, "gaps")))
        with self.assertRaises(ValueError):
            matrix("test", "none")

    def test_preconditioned_sparse_gradient_for_both_decisions(self):
        rng = np.random.default_rng(103)
        x = np.column_stack((np.ones(30), rng.normal(size=(30, 3))))
        z = csr_matrix(rng.integers(0, 2, size=(30, 12)).astype(np.float32))
        for classes in (2, 3):
            y = np.arange(len(x)) % classes
            w = rng.random(len(y))
            c = rng.uniform(0.7, 3, size=(16, 1))
            params = rng.normal(size=16 * (classes - 1))
            v = rng.normal(size=len(params))
            args = x, z, y, w, c, classes - 1
            _, g = objective(params, *args)
            hi = objective(params + v * 1e-5, *args)[0]
            lo = objective(params - v * 1e-5, *args)[0]
            self.assertAlmostEqual((hi - lo) / 2e-5, g @ v, places=6)

    def test_binary_positive_margin_and_three_class_actions(self):
        for outputs in (1, 2):
            y = np.arange(60) % (outputs + 1)
            x = np.zeros((len(y), 2))
            z = csr_matrix(np.eye(outputs + 1, dtype=np.float32)[y])
            model, stats = fit(x, z, y, outputs)
            values = predict(model, x, z)
            self.assertTrue(stats["success"])
            np.testing.assert_array_equal(np.column_stack((values, np.zeros(len(x)))).argmax(1), y)
