import io
import struct
import tempfile
import unittest
import wave
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soxr

from scripts import policy_sina_common as common
from scripts import policy_sina_pack as pack
from scripts import policy_sina_pcm as pcm
from scripts.policy_sina_cohort import Take


def wav(x, rate=44100):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(x.shape[1])
        out.setframerate(rate)
        out.setsampwidth(2)
        out.writeframes(x.astype("<i2").tobytes())
    return buffer.getvalue()


def archive(a, b):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as handle:
        handle.writestr("raw/1.wav", a)
        handle.writestr("raw/2.wav", b)
    return zipfile.ZipFile(data)


class PackTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.spool = Path(folder.name)
        self.x = (np.arange(44100, dtype=np.int32) % 10000 - 5000).astype("<i2")[:, None]
        self.rows = (
            Take("1", "raw/1.wav", "first", 2, "stress", "train", 1),
            Take("2", "raw/2.wav", "second", 1, "fast", "test", 2),
        )

    def test_no_peak_normalization_centering_padding_or_channel_selection(self):
        stereo = np.column_stack([self.x, self.x * 2])
        audio = wav(stereo)
        key, got = pack.convert(audio)
        expected = soxr.resample(self.x[:, 0].astype(float) * (1.5 / 32768), 44100, 16000, quality="HQ")
        self.assertEqual(key, common.sha(stereo.astype("<i2").tobytes()))
        np.testing.assert_array_equal(got, expected.astype("<f4"))
        self.assertEqual((got.dtype.str, got.shape), ("<f4", (16000,)))
        self.assertTrue(got.flags.c_contiguous)

    def test_native_sample_bytes_ignore_ancillary_chunks(self):
        raw = wav(self.x)
        trailer = b"JUNK" + struct.pack("<I", 3) + b"xxy\0"
        extra = b"RIFF" + struct.pack("<I", len(raw) + len(trailer) - 8) + raw[8:] + trailer
        with archive(raw, extra) as handle:
            _, collisions = pack.stage(handle, self.rows, self.spool)
        self.assertEqual(collisions["wav"]["groups"], 0)
        self.assertEqual(collisions["native"]["across_csif"], 1)
        self.assertEqual(collisions["uid"]["across_speaker"], 1)
        with self.assertRaises(ValueError):
            pack.convert(extra[:-12] + b"data" + extra[-8:])

    def test_distinct_sources_can_collapse_after_conversion(self):
        with archive(wav(self.x), wav(np.repeat(self.x, 2, axis=1))) as handle:
            _, collisions = pack.stage(handle, self.rows, self.spool)
        self.assertEqual(collisions["native"]["groups"], 0)
        self.assertEqual(collisions["uid"]["across_sicv"], 1)

    def test_missing_record_and_changed_geometry_fail(self):
        with archive(wav(self.x), wav(-self.x)) as handle:
            with self.assertRaises(ValueError):
                pack.stage(handle, self.rows[:1], self.spool)
        for raw in (wav(self.x, 16000), wav(np.column_stack([self.x, -self.x])), wav(self.x)[:-1]):
            with self.assertRaises(ValueError):
                pack.convert(raw)

    def test_blind_index_has_only_hashes_and_lengths(self):
        import json

        with archive(wav(self.x), wav(-self.x)) as handle:
            items, counts = pack.stage(handle, self.rows, self.spool)
        self.assertFalse(any(x["groups"] for x in counts.values()))
        with (
            patch.object(pcm, "DIRECTORY", self.spool / "blind"),
            patch.object(pcm, "INDEX", self.spool / "index.json"),
            patch.object(pack, "KEY", self.spool / "private.json"),
        ):
            receipt = pack.install(items, self.spool)
            index = json.loads(common.checked(pcm.INDEX, receipt["manifest_sha256"]))
            self.assertEqual(index, sorted([[r["uid"], 16000] for r in items]))
            self.assertEqual(receipt["totals"], {"records": 2, "samples": 32000, "ticks": 26})
            self.assertEqual(json.loads(common.checked(pack.KEY, receipt["cohort_sha256"])), items)
            self.assertEqual(receipt, pack.install(items, self.spool))
