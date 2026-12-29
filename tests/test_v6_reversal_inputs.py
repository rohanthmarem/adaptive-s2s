import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts import v6_reversal_inputs as inputs


class TokenSeal(unittest.TestCase):
    def test_reference_marker(self):
        self.assertEqual(inputs.hash_text(inputs.render(inputs.PROBE)), inputs.TEXT)
        self.assertEqual(inputs.render(inputs.PROBE).count("<|im_end|>"), 4)
        self.assertTrue(inputs.render(inputs.PROBE).endswith("<think>\n\n</think>\n\n"))
        for invalid in (
            inputs.PROBE[1:],
            inputs.PROBE[::-1],
            inputs.PROBE[:-1] + (("user", "<|im_start|>"),),
        ):
            with self.assertRaises(ValueError):
                inputs.render(invalid)

    def test_table_seal(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "batch.npz"
            arrays = {"test": np.arange(32, dtype=np.int64), "items": np.ones(14, np.bool_)}
            with self.assertRaises(ValueError):
                inputs.asset(path, arrays, False)
            value = inputs.asset(path, arrays, True)
            self.assertEqual(value, inputs.asset(path, arrays, False))
            self.assertEqual(len(value), 64)
            self.assertEqual(value, inputs.asset(path, arrays, True))
            for broken in (
                arrays | {"test": arrays["test"][::-1]},
                arrays | {"test": arrays["test"].astype(np.int32)},
                {"test": arrays["test"]},
            ):
                with self.assertRaises(ValueError):
                    inputs.asset(path, broken, True)

    def test_no_asset_redirection(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "batch.npz"
            q = Path(directory) / "other.npz"
            p.symlink_to(q)
            with self.assertRaises(ValueError):
                inputs.asset(p, {"test": np.arange(3)}, True)
            self.assertFalse(q.exists())
