import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts import v6_delivery_pool as pool
from scripts import v6_delivery_probe as probe


class FrozenProbe(unittest.TestCase):
    def setUp(self):
        graph = [(i, j) for i in range(5) for j in range(i)]
        self.y = np.array(graph * 7).reshape(-1)
        self.x = np.random.default_rng(56).normal(size=(len(self.y), 8))
        self.x[:, 1] = 0.1

    def test_balanced_pair_placebo(self):
        z, info = pool.reassign(self.y)
        np.testing.assert_array_equal(np.sort(z.reshape(-1, 2)), np.sort(self.y.reshape(-1, 2)))
        np.testing.assert_array_equal(np.bincount(z), np.bincount(self.y))
        np.testing.assert_array_equal(z, pool.reassign(self.y)[0])
        self.assertEqual(len(info), 10)
        self.assertEqual(sum(z != self.y), 60)
        self.assertTrue(all(v == {"pairs": 7, "swaps": 3} for v in info.values()))
        for y in [
            self.y[:-1],
            self.y * 0,
            self.y + 1,
            self.y.astype(float),
            self.y.reshape(-1, 2),
            np.array([], int),
        ]:
            with self.assertRaises(ValueError):
                pool.reassign(y)

    def test_penalty_not_scaled_by_validation(self):
        actual = probe.fit
        penalties = []

        def record(x, y, p):
            penalties.append(p)
            return actual(x, y, p)

        with patch.object(probe, "fit", record):
            model, info = pool.select(self.x, self.y, self.x * 2, self.y)
        self.assertEqual(penalties, [8 * p for p in probe.CONFIG["l2"]])
        self.assertEqual(len(info["grid"]), 20)
        np.testing.assert_allclose(model["mean"], self.x.mean(0))
        self.assertEqual(model["scale"][1], 1e-5)
        q = probe.probabilities(model, self.x * 2)
        self.assertAlmostEqual(
            probe.report(self.y, q)["nll"], info["grid"][info["selected"]]["nll"]
        )
        self.assertEqual(info["selected"], probe.best(info["grid"]))

    def test_width_scaling_is_invariant_to_duplicating_channels(self):
        probs = []
        for a in [self.x, np.tile(self.x, (1, 3))]:
            model, _ = pool.select(a, self.y, a, self.y)
            probs.append(probe.probabilities(model, a))
        np.testing.assert_allclose(*probs, atol=2e-5, rtol=0)

    def test_restore_order_after_length_batches_and_check_heads(self):
        class Echo(torch.nn.Module):
            def forward(self, x, valid):
                h = x[:, 0, :16]
                return h[:, 8:], h[:, :8], torch.cat([h, valid.sum(1, keepdim=True).float()], 1)

        model = Echo().eval()
        ticks = np.array([7, 2, 3, 1, 5, 7, 9, 3, 9, 2, 1, 4, 1, 2, 9, 2, 1], np.int32)
        frames = (
            np.random.default_rng(302).normal(size=(4 * int(ticks.sum()), 42)).astype(np.float32)
        )
        data = {"frames": frames, "ticks": ticks}
        expected = frames[(np.cumsum(ticks) - ticks) * 4, :16]
        with patch("v6_evaluate.calibrated", side_effect=lambda a, b, c: b):
            result = pool.hidden((model, None), data, expected)
            np.testing.assert_array_equal(result[:, :16], expected)
            np.testing.assert_array_equal(result[:, 16], ticks)
            with self.assertRaises(ValueError):
                pool.hidden((model, None), data, expected[::-1])
            with self.assertRaises(ValueError):
                pool.hidden((model, None), data | {"answer": None}, expected)
        self.assertFalse(model._forward_hooks)

    def test_names_and_stage_guards(self):
        self.assertEqual(len(pool.ARMS), 15)
        self.assertEqual(len(pool.ORDER), 21)
        with self.assertRaises(ValueError):
            pool.path("oops", "test")
        with self.assertRaises(ValueError):
            pool.path(probe.MODELS[-1], "")
        with self.assertRaises(ValueError):
            pool.stamp("test_and_dev")
        with self.assertRaises(ValueError):
            pool.model_path(probe.MODELS[-1])
        with self.assertRaises(ValueError):
            pool.readout("original", None, None)

    def test_invalid_row_mass_fails(self):
        good = {name: np.full((440, 5), 0.2) for name in pool.ORDER}
        pool.validate(good)
        for wrong in (
            np.ones((440, 5)),
            np.full((440, 5), np.nan),
            np.full((220, 5), 0.2),
            np.full((440, 5), -0.2),
        ):
            with self.assertRaises(ValueError):
                pool.validate(good | {pool.ORDER[0]: wrong})
        with self.assertRaises(ValueError):
            pool.validate(good | {"junk": good[pool.ORDER[0]]})
