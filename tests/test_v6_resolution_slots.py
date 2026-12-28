import unittest

import numpy as np

from scripts import v6_resolution_slots as slots


class SameTimedInput(unittest.TestCase):
    def setUp(self):
        self.original = np.zeros((2, 3, 9), np.float32)
        self.original[0, :2, -4:] = [[1, 1, 1, 1], [1.4, 0.4, 2, 4]]
        self.original[1, :3, -4:] = [[1, 1, 1, 1], [2, 1, 1, 1], [2.4, 0.4, 2, 4]]
        self.trial = np.concatenate((np.zeros((2, 3, 7), np.float32), self.original[:, :, -4:]), -1)

    def test_slot_count_padding_and_timing_are_exact(self):
        self.assertIsNone(slots.check_slots(self.trial, self.original, 7))
        for index in ((0, 0, -4), (0, 1, -2), (0, 2, 2), (1, 1, -3), (1, 2, -1)):
            y = self.trial.copy()
            y[index] += 1e-4
            with self.assertRaises(ValueError):
                slots.check_slots(y, self.original, 7)
        for x in (
            self.trial[::-1],
            self.trial[1:],
            self.trial[:, :2],
            self.trial.astype(float),
            self.trial[:, :, :-1],
        ):
            with self.assertRaises(ValueError):
                slots.check_slots(x, self.original, 7)
        y = self.trial.copy()
        y[1, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            slots.check_slots(y, self.original, 7)

    def test_pcm_and_panel_order_are_bound_separately(self):
        x = {"clips": [{"name": "quiet"}, {"name": "loud"}]}
        h = ["x", "y"]
        lengths = np.array([6, 9])
        info = {
            "order": slots.corpus.fingerprint(x),
            "pcm_order": slots.corpus.fingerprint(h),
            "total_ticks": 15,
            "slots": 5,
        }
        slots.identity(info, x, h, lengths)
        for y, z, w in (
            (x, h[::-1], lengths),
            ({"clips": x["clips"][::-1]}, h, lengths),
            (x, ["x", "x"], lengths),
            (x, h, np.array([7, 9])),
            (x, h, np.array([7, 8])),
        ):
            with self.assertRaises(ValueError):
                slots.identity(info, y, z, w)

    def test_frame_order_and_state_propagation(self):
        import torch

        class Codec:
            training = False
            broken = False

            def encode(self, x, state=None, condition=None):
                self.condition = condition
                prior = 0 if state is None or self.broken else state
                y = x[:, ::4].cumsum(1) + prior
                return y, y[:, -1:]

        model = Codec()
        frontend = slots.VerifiedEncoder(model, "mean")
        x = torch.ones(2, 96, 3)
        h = frontend.encode_ticks(x)
        self.assertEqual(h[0, -1, 0], 24)
        self.assertEqual(model.condition, "mean")
        self.assertEqual(frontend.worst, 0)
        model.broken = True
        with self.assertRaises(ValueError):
            frontend.encode_ticks(x)
