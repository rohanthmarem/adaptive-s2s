import copy
import json
import tempfile
import unittest
from pathlib import Path

from scripts import run_v6_polyglot as job


class DistillationReceiptTest(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(job.PLAN.read_bytes())
        self.assets = {name: "e" * 64 for name in job.ASSETS}
        self.files = {f"mel_{i:03d}.npz": "a" * 64 for i in range(12)}
        self.job = "4" * 32
        self.data = {
            "rows": 5778,
            "ticks": 194948,
            "files": self.files,
            "precision": "float16",
            "width": 80,
        }

    def test_bundle_permits_only_anonymous_features(self):
        request = job.request(self.data, self.assets, self.job)
        self.assertEqual(set(request), {"job", "files", "shards", "rows", "ticks"})
        self.assertEqual(request["files"], self.assets | self.files)
        self.assertEqual(request["shards"], list(self.files))
        self.assertEqual(request["job"], self.job)
        for override in [
            {"ticks": 196000},
            {"rows": 5777},
            {"precision": "float32"},
            {"width": 81},
            {"files": {}},
            {"files": self.files | {"names.json": "d" * 64}},
            {"files": self.files | {"mel_004.npz": "invalid"}},
            {"files": {"mel_010.npz": "a" * 64}},
        ]:
            with self.subTest(), self.assertRaises(ValueError):
                job.request(self.data | override, self.assets, self.job)
        for files, code in [
            (self.assets | {"mel_000.npz": "c" * 64}, self.job),
            (self.assets, "0" * 31),
        ]:
            with self.assertRaises(ValueError):
                job.request(self.data, files, code)

    def receipt(self, folder):
        return {
            "job": self.job,
            "request": job.digest(folder / "request.json"),
            "adapter": job.digest(folder / "adapter.pt"),
            "replay": "all_taps_equal",
            "device": "Tesla T4",
            "peak": 245000,
            "seconds": 925,
            "torch": "2.9.0",
            "training": {
                "updates": 2172,
                "examples": 34668,
                "parameters": 1327104,
                "backoffs": 0,
                "loss": [0.5] * 6,
            },
        }

    def test_preserves_every_epoch_and_requires_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "adapter.pt").write_bytes(b"test")
            (folder / "request.json").write_bytes(b"input")
            original = self.receipt(folder)
            job.validate(original, self.job, folder, self.config)
            for field, values in {
                "job": ["a" * 32],
                "device": ["L4"],
                "request": ["a" * 64],
                "adapter": ["b" * 64],
                "seconds": [0, float("inf")],
                "replay": [None],
                "peak": [-1, 17 * 2**30],
                "training": [{}],
                "updates": [2171, True],
                "parameters": [125432],
                "examples": [34667],
                "backoffs": [9000, "none"],
                "loss": [[0.1] * 5, [0.4] * 5 + [float("nan")], [0.2] * 5 + [2.701]],
            }.items():
                for value in values:
                    row = copy.deepcopy(original)
                    (row if field in row else row["training"])[field] = value
                    with self.subTest(field=field), self.assertRaises(ValueError):
                        job.validate(row, self.job, folder, self.config)

    def test_parameter_layout_has_all_projections(self):
        shapes = job.shapes(self.config)
        self.assertEqual(len(shapes), 144)
        self.assertEqual(shapes["layers.0.self_attn.k_proj.down.weight"], (8, 768))
        self.assertEqual(shapes["layers.11.fc2.down.weight"], (8, 3072))
        self.assertEqual(shapes["layers.6.fc1.up.weight"], (3072, 8))
        self.assertEqual(sum(x * y for x, y in shapes.values()), 1327104)
        self.assertEqual(
            set(job.ASSETS),
            {
                "plan.json",
                "v6_polyglot_gpu.py",
                "adaptive_s2s/chunk_teacher.py",
                "adaptive_s2s/polyglot_mel.py",
                "adaptive_s2s/polyglot.py",
                "scripts/v6_chunk_gpu.py",
            },
        )
