from __future__ import annotations

import unittest

import numpy as np

from scripts import policy_ami_yeah_blocks as blocks
from scripts import policy_ami_yeah_directional as network
from test_policy_ami_yeah_inventory import packet, views, window


class Comparison(unittest.TestCase):
    def setUp(self):
        self.shard = blocks.Shard(0, "fit", (window(1, 2), window(2, 1), window(3, 3)))
        self.group = next(self.shard.groups())
        self.values = views(self.group)

    def test_single_reset_both_angular_and_coordinate_tolerances(self):
        packed = network.unpad(self.values, self.group.lengths)
        gaps = network.difference(packed, packed)
        self.assertEqual(gaps, {"absolute": 0, "direction_l2": 0})
        changed = {k: x.copy() for k, x in packed.items()}
        changed["pair24"][0] += 0.0002
        with self.assertRaises(ValueError):
            network.difference(packed, changed)
        with self.assertRaises(ValueError):
            network.difference(packed, packed | {"low16": packed["low16"] + 0.0031})

    def test_exact_layout_rejects_even_one_changed_bit(self):
        packed = network.unpad(self.values, self.group.lengths)
        altered = packed["acted20"].copy()
        altered[0, 1] = np.nextafter(altered[0, 1], np.float32(1))
        self.assertGreater(network.difference(packed, packed | {"acted20": altered})["absolute"], 0)
        with self.assertRaises(ValueError):
            network.exact(packed, packed | {"acted20": altered})

    def test_future_check_compares_only_valid_whole_tick_prefix(self):
        counts = self.group.lengths
        limits = network.boundaries(counts)
        self.assertEqual(limits, (1, 1, 1))
        altered = {k: v.copy() for k, v in self.values.items()}
        altered["pair24"][1, 4] = 0
        network.exact(network.unpad(self.values, limits), network.unpad(altered, limits))
        altered["pair24"][1, 3] = 0
        with self.assertRaises(ValueError):
            network.exact(network.unpad(self.values, limits), network.unpad(altered, limits))

    def test_stem_replay_must_preserve_every_half_precision_frame(self):
        x = np.arange(24 * 512, dtype=np.float32).reshape(-1, 512).astype(np.float16)
        out = network.select_stem(x, self.shard, self.group)
        self.assertEqual([len(a) for a in out], [4, 8, 12])
        np.testing.assert_array_equal(out[0], x[8:12])
        with self.assertRaises(ValueError):
            network.select_stem(x[:-1], self.shard, self.group)
        with self.assertRaises(ValueError):
            network.select_stem(x.astype(np.float32), self.shard, self.group)

    def test_oracle_reconstructs_every_source_order_tick(self):
        arrays, _ = packet(self.shard, {self.group.key})
        network.compare_saved(self.shard, self.group, self.values, arrays)
        arrays["acted"][0, 1] += 0.01
        with self.assertRaises(ValueError):
            network.compare_saved(self.shard, self.group, self.values, arrays)
