import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from adaptive_s2s import polyglot as poly
from scripts import v6_polyglot_gpu as gpu

PLAN = json.loads(Path("experiments/encoder_v6/polyglot_plan.json").read_bytes())
TRAIN = PLAN["training"]


class PolyTrainingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rng = np.random.default_rng(842)
        cls.samples = [cls.rng.normal(size=(k * 8, 80)).astype(np.float16) for k in [2, 3, 1, 4, 5]]

    def test_batch_order_and_padding(self):
        x, n = gpu.batch(self.samples, [2, 3, 0], "cpu")
        self.assertEqual(n.tolist(), [1, 4, 2])
        self.assertEqual(x.dtype, torch.float32)
        self.assertEqual(x.shape, (3, 32, 80))
        self.assertTrue(torch.equal(x[0, :8], torch.tensor(self.samples[2]).float()))
        self.assertFalse(x[0, 8:].any())
        self.assertFalse(x[2, 16:].any())

    def test_masked_cosines(self):
        torch.manual_seed(87)
        x = [torch.randn(2, 12, 8, requires_grad=True) for _ in range(3)]
        y = [torch.randn(2, 12, 8) for _ in range(3)]
        n = torch.tensor([3, 1])
        target = 0
        for j, ticks in enumerate(n.tolist()):
            for a, b, w in zip(x, y, TRAIN["weight"], strict=True):
                p = a[j, : 4 * ticks]
                q = b[j, : 4 * ticks]
                mean = (1 - F.cosine_similarity(p, q, dim=-1)).mean()
                pool = 1 - F.cosine_similarity(p.mean(0), q.mean(0), dim=0)
                target += w * (mean + TRAIN["pool_weight"] * pool) / 2
        measured = gpu.risk(x, y, n, TRAIN)
        torch.testing.assert_close(measured, target)
        measured.backward()
        for a in x:
            self.assertFalse(a.grad[1, 4:].any())
            self.assertGreater(a.grad[1, :4].abs().sum().item(), 0)
        self.assertAlmostEqual(gpu.risk(y, y, n, TRAIN).item(), 0, places=6)
        with self.assertRaises(ValueError):
            gpu.risk(x, y[:2], n, TRAIN)

    def test_fixed_schedule(self):
        self.assertAlmostEqual(gpu.rate(1, 2172, TRAIN), TRAIN["lr"] / 90)
        self.assertAlmostEqual(gpu.rate(90, 2172, TRAIN), TRAIN["lr"])
        self.assertAlmostEqual(gpu.rate(2172, 2172, TRAIN), TRAIN["lr"] / 10)
        self.assertGreater(gpu.rate(1111, 2172, TRAIN), gpu.rate(1152, 2172, TRAIN))
        for n in [0, 2173]:
            with self.assertRaises(ValueError):
                gpu.rate(n, 2172, TRAIN)

    def test_reject_extra_data_and_foreign_job(self):
        files = {k: "d" * 64 for k in gpu.ASSETS | {"mel_000.npz"}}
        request = {
            "files": files,
            "job": "9" * 32,
            "shards": ["mel_000.npz"],
            "rows": 5778,
            "ticks": 194948,
        }
        gpu.layout(request, request["job"])
        for bad in [
            dict(request, job="8" * 32),
            dict(request, ticks=1),
            dict(request, rows=5777),
            dict(request, files=files | {"target": "f" * 64}),
            dict(request, files=files | {"mel_000.npz": "z" * 64}),
            dict(request, shards=["../mel_000.npz"]),
            dict(request, other="foreign"),
        ]:
            with self.subTest(), self.assertRaises(ValueError):
                gpu.layout(bad, request["job"])

    def test_pack_contains_just_frames_and_ticks(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "mel_000.npz"
            z = {"ticks": np.array([2, 3, 1, 4, 5]), "mel": np.concatenate(self.samples)}
            np.savez(p, **z)
            for sample, expected in zip(gpu.read_pack(p), self.samples, strict=True):
                np.testing.assert_array_equal(sample, expected)
            for change in (
                {"label": np.ones(5)},
                {"ticks": np.array([3, 3, 3])},
                {"mel": z["mel"].astype(np.float32)},
            ):
                np.savez(p, **(z | change))
                with self.assertRaises(ValueError):
                    gpu.read_pack(p)

    def test_fit_fixed_subset_replays(self):
        torch.manual_seed(871)
        shape = poly.Geometry(width=12, heads=3, depth=3, taps=(1, 2, 3), rank=2, limit=24)
        base = poly.Encoder(shape).eval().requires_grad_(False)
        originals = {k: v.clone() for k, v in base.state_dict().items()}
        cfg = TRAIN | {"batch": 2, "epochs": 2, "warmup_steps": 2, "rank": 2, "rows": 5}
        model, rec = gpu.fit(base, self.samples, cfg)
        self.assertEqual((rec["updates"], rec["examples"], rec["backoffs"]), (6, 10, 0))
        self.assertEqual(rec["parameters"], 3 * 18 * 12 * 2)
        self.assertEqual(len(rec["loss"]), 2)
        self.assertTrue(all(torch.equal(v, originals[k]) for k, v in base.state_dict().items()))
        values = gpu.weights(model)
        self.assertEqual(len(values), 3 * 6 * 2)
        self.assertTrue(all(v.abs().max().item() > 0 for v in values.values()))
        another, other = gpu.fit(base, self.samples, cfg)
        self.assertEqual(rec, other)
        self.assertTrue(all(torch.equal(v, values[k]) for k, v in gpu.weights(another).items()))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pt"
            torch.save(values, path)
            gpu.replay(path, base, model, self.samples)
            values.pop(next(iter(values)))
            torch.save(values, path)
            with self.assertRaises(ValueError):
                gpu.replay(path, base, model, self.samples)
