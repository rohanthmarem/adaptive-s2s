import copy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from adaptive_s2s import polyglot as poly
from adaptive_s2s import polyglot_mel as mel
from adaptive_s2s.listener_reference import pool
from scripts import v6_polyglot_pool as panel


def bundle():
    torch.manual_seed(144)
    shape = poly.Geometry(width=12, heads=3, depth=3, taps=(1, 2, 3), limit=32, rank=2)
    models = {
        name: poly.Encoder(shape, causal=True).eval().requires_grad_(False)
        for name in ("raw", "poly")
    }
    rng = np.random.default_rng(700)
    ticks = np.array([3, 1, 4, 1], np.int64)
    waves = [rng.normal(0, 0.1, n * 1280).astype(np.float32) for n in ticks]
    filters = np.eye(80, 201, dtype=np.float32) * 0.1
    return models, mel.StreamMel(filters), waves, ticks


def chunks(ticks):
    yield np.array([1, 3])
    yield np.array([0, 2])


class TestPool(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_taps_use_rounded_mel_preserve_recording_order_and_exclude_padding(self):
        models, frontend, waves, ticks = bundle()
        data = panel.encode(models, frontend, waves, ticks, chunks)
        self.assertEqual(set(data), {f"{name}{i}" for name in models for i in range(1, 4)})
        for row, (pcm, count) in enumerate(zip(waves, ticks, strict=True)):
            x = torch.from_numpy(frontend(pcm)[0].astype(np.float16)).float()[None]
            for name, model in models.items():
                for k, tap in enumerate(model(x), 1):
                    expected = pool(tap[0].numpy(), np.array([count * 4]))
                    np.testing.assert_allclose(
                        data[f"{name}{k}"][row], expected[0], atol=2e-5, rtol=1e-5
                    )
                    self.assertEqual(data[f"{name}{k}"].dtype, np.float32)

    def test_incomplete_duplicate_and_out_of_range_batch_indices_fail(self):
        models, f, waves, ticks = bundle()
        for values in ([1, 2], [1, 1, 2, 3], [1, 0, 2, 4], [-1, 0, 1, 2], [0.0, 1.0, 2.0, 3.0], []):
            with self.subTest(values=values), self.assertRaises(ValueError):
                panel.encode(models, f, waves, ticks, lambda t, group=values: [np.array(group)])
        with self.assertRaises(ValueError):
            panel.encode(models, f, waves, ticks, lambda t: [np.arange(3), np.arange(2, 4)])

    def test_fail_on_teacher_missing_arm_or_misaligned_clip(self):
        models, f, waves, ticks = bundle()
        for bad in (
            {"raw": models["raw"]},
            models
            | {
                "poly": poly.Encoder(models["raw"].shape, causal=False).eval().requires_grad_(False)
            },
        ):
            with self.assertRaises(ValueError):
                panel.encode(bad, f, waves, ticks, chunks)
        with self.assertRaises(ValueError):
            panel.encode(models, f, waves[::-1], ticks, chunks)
        models["raw"].train()
        with self.assertRaises(ValueError):
            panel.encode(models, f, waves, ticks, chunks)

    def test_bad_hidden_taps_rejected_before_pooling(self):
        models, f, waves, ticks = bundle()
        tap = torch.zeros(2, 4, 12)
        for bad in (tap[:, :2], tap.half(), tap + float("nan"), tap[:, :, :9]):
            with (
                self.subTest(dtype=bad.dtype, shape=bad.shape),
                patch.object(models["raw"], "forward", return_value=(bad, tap, tap)),
                self.assertRaises(ValueError),
            ):
                panel.encode(models, f, waves, ticks, chunks)

    def test_unknown_missing_corrupt_nonfinite_views(self):
        models, f, waves, ticks = bundle()
        views = panel.encode(models, f, waves, ticks, chunks)
        for bad in (
            views | {"other": views["raw2"]},
            views | {"poly1": views["poly1"][:3]},
            views | {"poly3": views["poly3"].astype(np.float64)},
            views | {"raw1": views["raw1"] * float("nan")},
            {},
        ):
            with self.assertRaises(ValueError):
                panel.validate(bad, len(ticks), models["raw"].shape)

    def test_cache_refuses_silent_rebuild_cross_branch_and_tampering(self):
        with TemporaryDirectory() as path:
            dst = Path(path) / "test.npz"
            models, f, waves, ticks = bundle()
            meta = {"ids": "abc", "group": 1}
            shape = models["raw"].shape

            def make():
                return panel.encode(models, f, waves, ticks, chunks)

            with self.assertRaises(ValueError):
                panel.block(dst, meta, len(ticks), shape)
            a = panel.block(dst, meta, len(ticks), shape, make)
            b = panel.block(dst, meta, len(ticks), shape, lambda: self.fail())
            for k in a:
                np.testing.assert_array_equal(a[k], b[k])
            with self.assertRaises(ValueError):
                panel.block(dst, meta | {"ids": "diff"}, len(ticks), shape, make)
            dst.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                panel.block(dst, meta, len(ticks), shape, make)
            dst.unlink()
            with self.assertRaises(ValueError):
                panel.block(dst, meta, len(ticks), shape, make)

    def test_sealed_proof_settings_are_mandatory(self):
        limits = {
            "signals": 2,
            "ticks": 16,
            "stream_float32_abs": 0.003,
            "merged_float32_abs": 0.003,
            "offline_float32_abs": 0.003,
            "logmel_abs": 0.0001,
            "atol_double": 1e-7,
        }
        metrics = {
            k: [0.0] * 3
            for k in ("merged", "online", "padding", "split", "prefix", "reset", "future", "reload")
        }
        proof = {
            "cpu_threads": 1,
            "mkldnn": False,
            "signals": 2,
            "ticks": 16,
            "max_errors": {
                "teacher": [0.0] * 3,
                "teacher_padding": [0.0] * 3,
                "frontend": {"online": 0.0, "reference": 0.0, "reset": 0.0, "future": 0.0},
                **{
                    k + "_" + dtype: copy.deepcopy(metrics)
                    for k in ("raw", "adapted")
                    for dtype in ("float32", "float64")
                },
            },
        }
        panel.fidelity(proof, limits)
        cfg = dict(limits, seed=296109)
        pr = {"lineage": {"settings": cfg}, "extra_seed": 296110, "study": "polyglot_stream_cpu64"}
        values = proof["max_errors"]
        one = {k: values[k] for k in ("teacher", "teacher_padding", "frontend")}
        for model in ("raw", "adapted"):
            one[model] = {
                "interface": values[model + "_float32"],
                "internal": values[model + "_float64"],
            }
        wide = {k: v for k, v in proof.items() if k != "max_errors"}
        wide.update(
            dispatch="float64_with_float32_taps",
            panels={"296109": one, "296110": copy.deepcopy(one)},
        )
        panel.validated_dispatch(wide, cfg, pr)
        for bad in (
            wide | {"dispatch": "float32"},
            wide | {"panels": {"296109": one}},
            wide | {"mkldnn": True},
        ):
            with self.assertRaises(ValueError):
                panel.validated_dispatch(bad, cfg, pr)
        for seed in ("296109", "296110"):
            bad = copy.deepcopy(wide)
            bad["panels"][seed]["teacher"][1] = 1e-6
            with self.assertRaises(ValueError):
                panel.validated_dispatch(bad, cfg, pr)
            for branch, group, error in (
                ("raw", "internal", 1e-6),
                ("adapted", "interface", 0.0031),
            ):
                bad = copy.deepcopy(wide)
                bad["panels"][seed][branch][group]["online"][2] = error
                with self.assertRaises(ValueError):
                    panel.validated_dispatch(bad, cfg, pr)
                bad["panels"][seed][branch].pop(group)
                with self.assertRaises(ValueError):
                    panel.validated_dispatch(bad, cfg, pr)
        with self.assertRaises(ValueError):
            panel.validated_dispatch(wide, cfg, pr | {"extra_seed": 296109})
        for key, value in (("cpu_threads", 4), ("mkldnn", True), ("ticks", 8), ("signals", 1)):
            with self.assertRaises(ValueError):
                panel.fidelity(proof | {key: value}, limits)
        for k, x in (
            ("future", 1e-8),
            ("reset", 1e-8),
            ("merged", float("nan")),
            ("padding", -0.2),
            ("split", 0.0031),
            ("reload", 1.0e-4),
        ):
            bad = copy.deepcopy(proof)
            bad["max_errors"]["adapted_float32"][k][2] = x
            with self.assertRaises(ValueError):
                panel.fidelity(bad, limits)
        for name in ("adapted_float64", "raw_float32", "teacher", "frontend"):
            bad = copy.deepcopy(proof)
            bad["max_errors"].pop(name)
            with self.assertRaises(ValueError):
                panel.fidelity(bad, limits)
