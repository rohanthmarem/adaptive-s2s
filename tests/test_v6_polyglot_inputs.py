import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts import v6_polyglot_inputs as subject
from scripts.v6_cache import digest


class PacksTest(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.base = Path(d.name)
        self.path = self.base / "mel_000.npz"
        self.filters = np.random.default_rng(4).uniform(0, 0.02, (80, 201)).astype(np.float32)
        self.ticks = np.array([3, 4, 1], np.int64)
        self.waves = [np.zeros(1280 * n, np.float32) for n in self.ticks]
        self.meta = {"sequence": 41, "split": "synthetic"}

    def create(self):
        return subject.part(
            self.path, self.ticks, self.meta, lambda: self.waves, subject.StreamMel(self.filters)
        )

    def test_save_verify_and_immutable(self):
        first = self.create()
        self.assertEqual(first, digest(self.path))
        with np.load(self.path, allow_pickle=False) as z:
            self.assertEqual(set(z.files), {"mel", "ticks"})
            self.assertEqual(z["mel"].shape, (64, 80))
            self.assertEqual(z["mel"].dtype, np.float16)
            self.assertTrue((z["mel"] == -1.5).all())
        self.assertEqual(first, subject.part(self.path, self.ticks, self.meta))
        with self.assertRaises(ValueError):
            subject.part(self.path, self.ticks[::-1], self.meta)
        with self.assertRaises(ValueError):
            subject.part(self.path, self.ticks, self.meta | {"sequence": 40})
        self.assertEqual(
            first,
            subject.part(
                self.path, self.ticks, self.meta, lambda: 1 / 0, subject.StreamMel(self.filters)
            ),
        )

    def test_orphan_and_corruption(self):
        with self.assertRaises(ValueError):
            subject.part(self.path, self.ticks, self.meta)
        self.create()
        temp = self.path.read_bytes()
        self.path.write_bytes(temp + b"X")
        with self.assertRaises(ValueError):
            self.create()
        self.path.unlink()
        with self.assertRaises(ValueError):
            self.create()
        self.path.with_suffix(".json").unlink()
        self.path.write_bytes(temp)
        with self.assertRaises(ValueError):
            self.create()

    def test_group_layout_invariants(self):
        spec = {"rows": 3, "ticks": 8, "mel_frames": 64}
        subject.counts(self.ticks, spec)
        for k, value in spec.items():
            with self.subTest(k=k), self.assertRaises(ValueError):
                subject.counts(self.ticks, spec | {k: value - 1})
        for ticks in [
            self.ticks.astype(np.int32),
            np.array([4, 0, 4]),
            np.array([2, -1, 7]),
            self.ticks[:, None],
        ]:
            with self.subTest(), self.assertRaises(ValueError):
                subject.counts(ticks, spec)

    def test_pinned_preprocessor(self):
        p = self.base / "preprocessor_config.json"
        data = {
            "sampling_rate": 16000,
            "feature_size": 80,
            "hop_length": 160,
            "n_fft": 400,
            "mel_filters": self.filters.tolist(),
        }
        p.write_text(json.dumps(data))
        info = {"sha256": digest(p), "bytes": p.stat().st_size}
        model = subject.frontend(p, info)
        self.assertEqual(model(self.waves[0])[0].shape, (24, 80))
        for override in [{"sha256": "0" * 64}, {"bytes": 0}]:
            with self.subTest(), self.assertRaises(ValueError):
                subject.frontend(p, info | override)
        for name in ("sampling_rate", "feature_size", "hop_length", "n_fft"):
            p.write_text(json.dumps(data | {name: 0}))
            with self.subTest(), self.assertRaises(ValueError):
                subject.frontend(p, {"sha256": digest(p), "bytes": p.stat().st_size})
