from pathlib import Path
from tempfile import TemporaryDirectory
from typing import ClassVar
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from scripts import v6_polyglot_reader as r


class Inputs(TestCase):
    def test_locked_arms(self):
        self.assertEqual(set(r.pool.NAMES), set(r.mix.NAMES))
        r.mix.validate_design(r.pool.NAMES, 192)
        for bad in (["x"], list(r.pool.NAMES) + ["small"], list(r.pool.NAMES)[1:]):
            with self.assertRaises(ValueError):
                r.mix.validate_design(bad, 192)
        with self.assertRaises(ValueError):
            r.mix.validate_design(r.pool.NAMES, 96)

    def test_locked_projections(self):
        self.assertEqual(r.shared({"a": 1}, {"a": 1, "projection": {"x": "z"}}), {"x": "z"})
        with self.assertRaises(ValueError):
            r.shared({"a": 0}, {"a": 1, "projection": {}})
        with self.assertRaises(ValueError):
            r.shared({"a": 0}, {"a": 0, "b": 2, "projection": {}})

    def test_preserve_baseline(self):
        with TemporaryDirectory() as tmp:
            old = Path(tmp)
            baseline = {"wf4": "immutable"}
            called = []

            def fitter(path, rows, train, meta, build, rank):
                called.append((path, rows, train, meta, build, rank))
                return object(), baseline.get(meta["view"], "new")

            for name in r.pool.NAMES:
                if name in r.pool.SHARED:
                    baseline[name] = "immutable"
            features = {name: 123 for name in r.pool.NAMES}
            bases, record = r.projections(
                features, "mask", {"b": 1}, True, old, {"a": 1}, baseline, 192, fitter
            )
            self.assertEqual(set(bases), set(features))
            self.assertEqual(len(called), len(features))
            for name, (path, x, mask, meta, build, rank) in zip(r.pool.NAMES, called, strict=True):
                shared = name in r.pool.SHARED
                self.assertEqual(path, (old if shared else r.pool.ROOT) / "pca" / (name + ".npz"))
                self.assertEqual(meta, ({"a": 1} if shared else {"b": 1}) | {"view": name})
                self.assertEqual(record[name], "immutable" if shared else "new")
                self.assertEqual((x, mask, build, rank), (123, "mask", not shared, 192))
            with self.assertRaises(ValueError):
                r.projections(
                    features, None, {}, False, old, {}, baseline | {"wf4": "other"}, 192, fitter
                )

    def test_no_training_on_read(self):
        class Prior:
            @staticmethod
            def learn(*args):
                raise AssertionError("learned")

            @staticmethod
            def restore(*args):
                raise FileNotFoundError()

        with TemporaryDirectory() as tmp, patch.object(r.pool, "ROOT", Path(tmp)):
            for build in (True, False):
                path = Path(tmp) / "heads" / "fusion.0.1.json"
                if build:
                    path.parent.mkdir()
                    path.touch()
                with self.assertRaises(FileNotFoundError):
                    r.restore(
                        Prior, "fusion", 0, 1, {}, {"exponents": [0, 0.25]}, 1 if build else None
                    )

    def test_orders(self):
        seq = [1, 2, 3]
        names = ["self", "foreign", "empty", "repeated_current"]
        x = np.arange(8, dtype=np.float32).reshape(2, 4)
        banks = [{k: x + idx for k in r.pool.NAMES} for idx in (0, 15)]
        observations = []

        class Reference:
            SEEDS = seq
            CFG: ClassVar = {"names": names, "rank": 4, "exponents": [0, 0.25]}

            @staticmethod
            def estimate(net, values, part, t):
                observations.append((net, values, part, t))
                return {
                    k: np.full((8, 2, 8), net + j * 10.0, np.float32) for j, k in enumerate(names)
                }

        class Base:
            prior = Reference

            @staticmethod
            def chosen(row):
                return 1

        groups = [[{"seed": s, "inverse_temperature": 1 + s * 0.05} for s in seq] for _ in range(2)]

        def loader(previous, arm, power, seed, stamp, cfg):
            return seed, groups[power][seed - 1]

        with patch.object(r, "restore", loader):
            out = r.predict(Base, "fusion", banks, {"actors": [1, 2]}, {"cases": groups}, {})
            self.assertEqual(out.shape, (3, 4, 8, 2, 8))
            self.assertEqual(out[1, 2, 5, 1, 3], 22.0)
            for i, (net, values, part, alpha) in enumerate(observations):
                torch.testing.assert_close(values[:, :4], torch.from_numpy(x + 15), atol=0, rtol=0)
                self.assertEqual(
                    (net, alpha, part), (i + 1, 1 + (i + 1) * 0.05, {"actors": [1, 2]})
                )
            groups[1].reverse()
            with self.assertRaises(ValueError):
                r.predict(Base, "fusion", banks, {}, {"cases": groups}, {})
