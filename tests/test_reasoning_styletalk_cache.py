import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.reasoning_direct_store import read, sha
from scripts.reasoning_styletalk_cache import DESIGN, SHARED, layout, persist, pool, read_current
from scripts.reasoning_styletalk_stage import enforce, window


def fake(length, code):
    return dict(rate=16000, width=2, channels=1, frames=length, sha256=code)


class TestCache(unittest.TestCase):
    def test_tied_lengths_and_exclusions(self):
        records = {
            "a" * 64: fake(1290, "one"),
            "b" * 64: fake(1280, "two"),
            "c" * 64: fake(1279, "three"),
            "d" * 64: fake(2600, "four"),
            "e" * 64: fake(2600, "four"),
        }
        keys, repeated, short = layout(dict(reversed(list(records.items()))))
        self.assertEqual(keys, ["a" * 64, "b" * 64])
        self.assertEqual(set(repeated), {"d" * 64, "e" * 64})
        self.assertEqual(short, ["c" * 64])

    def test_metadata_and_opaque_keys(self):
        for key, row in [("not_a_key", fake(1280, "ok")), ("a" * 64, fake(1280, "ok") | {"rate": 8000})]:
            with self.assertRaises(ValueError):
                layout({key: row})

    def test_pcm_scaling_and_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw = np.array([-32768, 0, 16384], dtype="<i2").tobytes()
            key = "a" * 64
            (root / (key + ".pcm")).write_bytes(raw)
            wave = read_current(root, key, fake(3, sha(raw)))
            np.testing.assert_array_equal(wave, [-1, 0, .5])
            with self.assertRaisesRegex(ValueError, "signal_digest"):
                read_current(root, key, fake(3, "not_a_match"))

    def test_pool_exact_boundaries_and_population_sd(self):
        values = np.array([[1], [3], [90]], dtype=np.float32)
        np.testing.assert_array_equal(pool(values, [2, 1]), [[2, 1], [90, 0]])
        for lengths in ([2, 0, 1], [1, 1], [3, 1]):
            with self.assertRaises(ValueError):
                pool(values, lengths)

    def test_roundtrip_and_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = {key: np.array([1]) for key in SHARED}
            self.assertGreater(persist(root, "small", raw)["bytes"], 0)
            with self.assertRaisesRegex(ValueError, "changed_control"):
                persist(root, "wide", raw | {"ticks": np.array([2])})

    def test_guard_limits(self):
        cfg = read(DESIGN)["schema"]
        start, stop = window(cfg)
        self.assertEqual(stop - start, 180)
        self.assertEqual(cfg["maximum_seconds"], 120)
        for name, cap in (("small", 1100), ("wide", 2200)):
            self.assertEqual(cfg["caps"][name], cap)
            cfg["combined_mib"] = cap
            enforce(cfg, start, True, 9.8, 1, 0, 0, cap)
            enforce(cfg, start, False, 8.8, 1, 0, 0, cap)
            for idx, value in [(0, stop), (2, 9.79), (3, 2), (4, .001), (5, 1), (6, cap + 1)]:
                args = [start, True, 9.8, 1, 0, 0, cap]
                args[idx] = value
                with self.assertRaises(ValueError):
                    enforce(cfg, *args)
