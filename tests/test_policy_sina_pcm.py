import hashlib
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import policy_sina_common as common
from scripts import policy_sina_pcm as src


def uid(raw):
    return hashlib.sha256(raw).hexdigest()


class PCMTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.files = self.folder / "pcm"
        self.files.mkdir()
        self.index = self.folder / "index.json"
        self.rows = []
        for size in (1280, 1281, 24):
            raw = struct.pack("<f", 0.1) + b"\0" * (4 * (size - 1))
            name = uid(raw)
            (self.files / (name + ".f32")).write_bytes(raw)
            self.rows.append([name, size])
        self.rows.sort()
        self.totals = {"records": 3, "samples": 2585, "ticks": 4}
        self.index.write_bytes(common.encoded(self.rows))
        self.receipt = {
            "stage": "blind_pcm",
            "dtype": "<f4",
            "sample_rate": 16000,
            "totals": self.totals,
            "manifest_sha256": uid(self.index.read_bytes()),
            "sources": {"reader": "verified"},
        }
        self.enterContext(patch.object(src, "DIRECTORY", self.files))
        self.enterContext(patch.object(src, "INDEX", self.index))
        self.enterContext(patch.object(common, "receipt", return_value=(self.receipt, "unused")))
        self.enterContext(patch.object(common, "sources", return_value={"reader": "verified"}))

    def test_capture_receives_writable_complete_unpadded_hash_bound_pcm_only(self):
        self.assertEqual(src.manifest(), tuple(map(tuple, self.rows)))
        for (expected, size), (name, waveform) in zip(self.rows, src.clips(), strict=True):
            self.assertEqual((name, waveform.shape, waveform.dtype.str), (expected, (size,), "<f4"))
            self.assertEqual(uid(waveform.tobytes()), name)
            self.assertTrue(waveform.flags.writeable and waveform.flags.c_contiguous)
            waveform[:] = 0
        name, waveform = next(src.clips())
        self.assertEqual(uid(waveform.tobytes()), name)

    def test_only_sorted_distinct_exact_pairs(self):
        first = self.rows[0]
        for malformed in (
            self.rows[::-1], [first, *self.rows], [first + ["other"], *self.rows[1:]],
            [[first[0], True], *self.rows[1:]], [["G" * 64, first[1]], *self.rows[1:]],
        ):
            with self.assertRaises(ValueError):
                src.validate(malformed, self.totals)
        with self.assertRaises(ValueError):
            src.validate(self.rows, self.totals | {"samples": 2586})

    def test_tampered_pcm_index_and_source(self):
        path = self.files / (self.rows[0][0] + ".f32")
        path.write_bytes(b"\0" * path.stat().st_size)
        with self.assertRaises(ValueError):
            next(src.clips())
        path.unlink()
        with self.assertRaises(ValueError):
            src.manifest()
        self.index.write_bytes(b"[]")
        with self.assertRaisesRegex(ValueError, "digest"):
            src.manifest()
        self.receipt["sources"] = {"reader": "different"}
        with self.assertRaisesRegex(ValueError, "reader"):
            src.manifest()

    def test_bad_waveforms_rejected_even_if_hashed(self):
        path = self.folder / "samples"
        for value in (float("nan"), float("inf"), 0.0):
            raw = struct.pack("<ff", value, 0.0)
            path.write_bytes(raw)
            with self.assertRaises(ValueError):
                src.read(path, uid(raw), 2)
