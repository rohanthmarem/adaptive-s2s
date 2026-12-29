import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts import v6_attention_initial as initial


class InitialBytes(unittest.TestCase):
    def test_exact_key_shape_dtype_and_data(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "seed.npz"
            arrays = {"weight": np.arange(8, dtype=np.float32).reshape(2, 4)}
            shapes = {"weight": (2, 4)}
            checksum = initial.checksum(arrays)
            np.savez(target, **arrays)
            np.testing.assert_array_equal(
                initial.read(target, shapes, checksum)["weight"], arrays["weight"]
            )
            for damaged in (
                {"weight": arrays["weight"].reshape(4, 2)},
                {"weight": arrays["weight"].astype(np.float64)},
                {"weight": arrays["weight"] + 1},
                {"other": arrays["weight"]},
                {**arrays, "hidden": arrays["weight"]},
            ):
                np.savez(target, **damaged)
                with self.assertRaises(ValueError):
                    initial.read(target, shapes, checksum)
            target.unlink()
            with self.assertRaises(ValueError):
                initial.read(target, shapes, checksum)

    def test_no_unpinned_seed(self):
        with self.assertRaises(ValueError):
            initial.reference(296208)
