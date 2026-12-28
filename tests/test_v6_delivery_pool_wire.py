import unittest

import numpy as np

from scripts import v6_delivery_pool_wire as wire


class TestOrder(unittest.TestCase):
    def test_all_samples_are_checked_before_emitting_in_panel_order(self):
        hashes = ["a", "b", "c"]
        examples = [
            {
                "audio_sha256": h,
                "duration_seconds": 1,
                "sample_rate": 16000,
                "delivery": "not for reader",
            }
            for h in hashes
        ]
        waves = {key: np.arange(1532 + i, dtype=np.float32) for i, key in enumerate(hashes)}

        def decode(descriptor, key):
            self.assertEqual(set(descriptor), {"audio_sha256", "duration_seconds", "sample_rate"})
            return waves[key]

        ordered = wire.align(examples, [("c", "c"), ("b", "b"), ("a", "a")], decode)
        self.assertEqual([len(w) for w in ordered], [1532, 1533, 1534])
        for keys in ["ab", "abcd", "abbc"]:
            with self.assertRaises(ValueError):
                wire.align(examples, [(k, k) for k in keys], decode)
        for bad in [np.array([True]), np.ones((2048, 1)), np.full(2048, np.inf, dtype=np.float32)]:
            corrupt = waves | {"b": bad}
            with self.assertRaises(ValueError):
                wire.align(examples, [(k, k) for k in hashes], lambda desc, k, x=corrupt: x[k])

    def test_new_utterance_ordinals_must_match_the_reference(self):
        data = np.tile([0.10, 0.15, 0.50, 0.15, 0.10], (3, 1))
        elapsed = [0.005, 0.002, 0.003]
        self.assertTrue(wire.compare(data, data, ["stream"] * 3, elapsed)["pass"])
        self.assertFalse(wire.compare(data, data, ["stream", "stream", "replay"], elapsed)["pass"])
        changed = data.copy()
        changed[1] = data[1, ::-1]
        changed[1, [1, 2]] = data[1, [2, 1]]
        self.assertFalse(wire.compare(data, changed, ["stream"] * 3, elapsed)["pass"])
        same = data.copy()
        same[1, [0, 4]] += [0.001, -0.001]
        self.assertFalse(wire.compare(data, same, ["stream"] * 3, elapsed)["pass"])
        with self.assertRaises(ValueError):
            wire.compare(data, data, ["stream"] * 3, elapsed[:-1])
        with self.assertRaises(ValueError):
            wire.compare(data, data, ["stream"] * 3, [-1, 0, 0])
