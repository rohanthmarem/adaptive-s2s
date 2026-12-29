import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
import soxr

from adaptive_s2s.polyglot_mel import StreamMel, pack
from scripts import v6_polyglot_source as source


class AudioOnlyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.rows = [
            {
                "corpus": "ravdess",
                "id": f"r{i}",
                "speaker": f"s{fold}",
                "fold": fold,
                "n_ticks": n,
                "path": str(self.root / f"test{i}.wav"),
            }
            for i, (fold, n) in enumerate(
                zip((4, 3, -1, 0, 1, 3, 2), (1, 2, 3, 4, 5, 6, 1), strict=True)
            )
        ]

    def test_no_eval_or_reordering(self):
        ids, ticks = source.select(self.rows)
        self.assertEqual(ids, [1, 3, 4, 5, 6])
        self.assertEqual(ticks.dtype, np.int64)
        np.testing.assert_array_equal(ticks, [2, 4, 5, 6, 1])
        self.assertEqual(source.spans(ticks, 6), [(0, 2), (2, 3), (3, 4), (4, 5)])

    def test_identity_and_malformed(self):
        for k, v in (
            ("id", "r1"),
            ("corpus", "other"),
            ("fold", False),
            ("speaker", "s3"),
            ("fold", 5),
            ("n_ticks", 65),
        ):
            changed = [self.rows[0] | {k: v}, *self.rows[1:]]
            with self.subTest(k=k), self.assertRaises(ValueError):
                source.select(changed)
        for ticks in ([7], [1, 0], []):
            with self.assertRaises(ValueError):
                source.spans(np.array(ticks, np.int64), 6)

    def test_stereo_conversion_and_digest_before_trim(self):
        arrays = []
        for row in self.rows:
            x = (
                np.random.default_rng(row["n_ticks"])
                .normal(0, 0.04, (row["n_ticks"] * 2560 + 412, 2))
                .astype(np.float32)
            )
            sf.write(row["path"], x, 32000, subtype="FLOAT")
            expected = soxr.resample(x.mean(axis=1), 32000, 16000).astype(np.float32)
            arrays.append(expected)
        path = self.root / "index.npz"
        ids = np.array([json.dumps(row["path"]) for row in self.rows])
        hashes = np.array([hashlib.sha256(x.tobytes()).hexdigest() for x in arrays])
        np.savez(path, ids=ids, hashes=hashes)
        read = source.pcm_reader(self.rows, path)
        for i, row in enumerate(self.rows):
            np.testing.assert_array_equal(read(i), arrays[i][: row["n_ticks"] * 1280])
        np.savez(path, ids=ids[::-1], hashes=hashes)
        with self.assertRaises(ValueError):
            source.pcm_reader(self.rows, path)
        hashes[0] = hashlib.sha256(read(0).tobytes()).hexdigest()
        np.savez(path, ids=ids, hashes=hashes)
        with self.assertRaises(ValueError):
            source.pcm_reader(self.rows, path)(0)

    def test_streaming_equivalent(self):
        model = StreamMel(np.ones((80, 201), np.float32))
        _, ticks = source.select(self.rows)
        waves = [
            np.random.default_rng(i).normal(0, 0.1, n * 1280).astype(np.float32)
            for i, n in enumerate(ticks)
        ]
        expected = pack(model, waves, ticks)
        actual = source.stream_pack(model, iter(waves), ticks)
        for key in expected:
            np.testing.assert_array_equal(actual[key], expected[key])
        for missing in (waves[:-1], waves + waves[:1], [[0.0] * 2500, *waves[1:]], waves[::-1]):
            with self.assertRaises(ValueError):
                source.stream_pack(model, iter(missing), ticks)
