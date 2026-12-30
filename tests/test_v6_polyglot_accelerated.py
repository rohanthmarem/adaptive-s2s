import io
import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np
import torch

from adaptive_s2s import polyglot as poly
from adaptive_s2s import polyglot_mel as mel
from adaptive_s2s.listener_reference import pool
from scripts import v6_gated_pool as gated
from scripts import v6_polyglot_accelerated as fast
from scripts import v6_polyglot_pool as frozen
from scripts import v6_polyglot_precision as cpu


def inputs(ticks):
    rng = np.random.default_rng(1141)
    frontend = mel.StreamMel(rng.uniform(0, 0.05, (80, 201)).astype(np.float32))
    waves = [rng.uniform(-0.2, 0.2, n * mel.TICK).astype(np.float32) for n in ticks]
    return frontend, waves, mel.pack(frontend, waves, ticks)


class GroupTests(unittest.TestCase):
    def test_stable_groups_match_frozen_scheduler_at_both_limits(self):
        for ticks in (
            [1, 1, 7, 3, 7, 1, 7, 7, 1, 2, 2, 1, 53, 53, 16],
            [64, 64, 64, 64, 64, 127, 128, 129, 256],
            [64] * 64,
        ):
            counts = np.asarray(ticks, dtype=np.int64)
            found = [x.tolist() for x in fast.batches(counts)]
            self.assertEqual(found, [x.tolist() for x in gated.batches(counts)])
            self.assertEqual(sum(found, []), counts.argsort(kind="stable").tolist())

    def test_partial_and_oversized_blocks_rejected(self):
        for ticks in ([], [257], [-1], [0], [1.0], [True], [[1]], [1] * 65):
            with self.subTest(ticks=ticks), self.assertRaises(ValueError):
                list(fast.batches(np.asarray(ticks)))

    def test_four_frame_attention_and_padding(self):
        good, mask = fast.masks(torch.tensor([4, 12]), 12)
        self.assertEqual(mask.dtype, torch.double)
        np.testing.assert_array_equal(good.sum(1).numpy(), [4, 12])
        for i, n in enumerate([4, 12]):
            for q in range(12):
                for k in range(12):
                    expected = 0 if k < n and k // 4 <= q // 4 else -np.inf
                    self.assertEqual(float(mask[i, 0, q, k]), expected)


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        cls.addClassCleanup(setattr, torch.backends.mkldnn, "enabled", torch.backends.mkldnn.enabled)
        torch.set_num_threads(1)
        torch.backends.mkldnn.enabled = False
        shape = poly.Geometry(width=16, heads=2, depth=12, taps=(4, 8, 12), limit=48, rank=2)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(172)
            teacher = poly.Encoder(shape).eval().requires_grad_(False)
            updates = {
                k: torch.randn_like(v) * 0.04
                for k, v in poly.convert(teacher).named_parameters()
                if v.requires_grad
            }
            cls.models = {"raw": cpu.build(teacher, None), "poly": cpu.build(teacher, updates)}
        cls.ticks = np.array([3, 1, 4, 11, 5, 2, 5, 2, 4, 12, 1, 6, 7], np.int64)
        cls.frontend, cls.waves, cls.packet = inputs(cls.ticks)

    def setUp(self):
        self.engine = fast.Engine(self.models, "cpu")

    def test_cpu_replay_through_original_precision_interface_and_pool(self):
        expected = frozen.encode(
            self.models, self.frontend, self.waves, self.ticks, gated.batches
        )
        blob = io.BytesIO()
        np.savez(blob, **self.packet)
        blob.seek(0)
        with np.load(blob, allow_pickle=False) as packet:
            actual = self.engine.encode(packet)
        keys = ["raw4", "raw8", "raw12", "poly4", "poly8", "poly12"]
        self.assertEqual(list(actual), keys)
        self.assertEqual(list(expected), keys)
        frozen.validate(actual, len(self.ticks), self.engine.shape)
        for key in keys:
            np.testing.assert_array_equal(actual[key], expected[key])
        self.assertFalse(np.array_equal(actual["raw4"], actual["poly4"]))

    def test_ungrouped_independent_clips_match_double_probes_before_pool(self):
        probes = self.engine.probe(self.packet)
        result = self.engine.encode(self.packet)
        waves = mel.unpack(self.packet, self.ticks)
        for arm, wrapper in self.models.items():
            reference = [
                wrapper.core(torch.from_numpy(clip).double()[None, :]) for clip in waves
            ]
            for k, rows in zip(wrapper.shape.taps, zip(*reference, strict=True), strict=True):
                key = f"{arm}{k}"
                states = torch.cat(rows, 1)[0].numpy()
                self.assertEqual(probes[key].dtype, np.float64)
                np.testing.assert_allclose(probes[key], states, atol=1e-7, rtol=0)
                pooled = pool(probes[key].astype(np.float32), self.ticks * 4)
                self.assertEqual(result[key].tobytes(), pooled.tobytes())

    def test_future_tail_no_cross_turn_effect_and_exact_reset(self):
        probes = self.engine.probe(self.packet)
        other = self.packet["mel"].copy()
        other[8:24] = -1
        changed = self.engine.probe(self.packet | {"mel": other})
        reset = self.engine.probe(self.packet)
        for k, expected in probes.items():
            np.testing.assert_array_equal(changed[k][:4], expected[:4])
            np.testing.assert_array_equal(changed[k][12:], expected[12:])
            np.testing.assert_array_equal(reset[k], expected)
            self.assertFalse(np.array_equal(changed[k][4:12], expected[4:12]))

    def test_single_tick_and_every_tied_duration(self):
        for ticks in (np.ones(1, np.int64), np.ones(7, np.int64), np.full(8, 6, np.int64)):
            frontend, waves, packet = inputs(ticks)
            actual = self.engine.encode(packet)
            expected = frozen.encode(self.models, frontend, waves, ticks, gated.batches)
            for key in expected:
                np.testing.assert_array_equal(actual[key], expected[key])

    def test_fail_closed_on_bad_inputs_before_attention(self):
        packet = self.packet
        x = packet["mel"]
        for broken in (
            packet | {"other": self.ticks},
            packet | {"ticks": self.ticks.astype(np.int32)},
            packet | {"mel": x.astype(np.float32)},
            packet | {"mel": x[:-1]},
            packet | {"mel": np.full_like(x, np.inf)},
            {"ticks": np.array([13], np.int64), "mel": np.ones((104, 80), np.float16)},
            {"ticks": self.ticks},
        ):
            with patch.object(self.engine, "_forward") as run, self.assertRaises(ValueError):
                self.engine.encode(broken)
            run.assert_not_called()

    def test_reject_unsupported_precision_training_unmerged_or_noncausal(self):
        raw = self.models["raw"].core
        teacher = poly.Encoder(raw.shape).double().eval().requires_grad_(False)
        for bad in (
            {"raw": raw},
            self.models | {"extra": raw},
            self.models | {"raw": deepcopy(raw).float()},
            self.models | {"raw": deepcopy(raw).train()},
            self.models | {"raw": deepcopy(raw).requires_grad_(True)},
            self.models | {"raw": teacher},
            self.models | {"raw": poly.convert(teacher).eval().requires_grad_(False)},
        ):
            with self.assertRaises(ValueError):
                fast.Engine(bad, "cpu")
        for device in ("cuda", "mps"):
            with self.assertRaises(ValueError):
                fast.Engine(self.models, device)
        with torch.autocast("cpu", dtype=torch.bfloat16), self.assertRaises(ValueError):
            self.engine.encode(self.packet)

    def test_malformed_or_nonfinite_taps_and_changed_dispatch(self):
        model = deepcopy(self.models["raw"].core)
        engine = fast.Engine(self.models | {"raw": model}, "cpu")
        for broken in (
            lambda x: x.float(),
            lambda x: x[:, :-1],
            lambda x: x * float("nan"),
            lambda x: x + 1e42,
        ):
            with patch.object(model.layer_norm, "forward", side_effect=broken), self.assertRaises(
                ValueError
            ):
                engine.encode(self.packet)
        model.train()
        with self.assertRaises(ValueError):
            engine.probe(self.packet)

    def test_synthetic_self_test_restores_rng(self):
        before = torch.random.get_rng_state().clone()
        result = fast.self_test("cpu")
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertEqual(result["device"], "cpu")
        self.assertEqual((result["future"], result["reset"]), (0, 0))
        self.assertEqual(len(result["taps"]), 6)
        for error in result["taps"].values():
            self.assertLessEqual(error["internal"], 1e-7)
            self.assertLessEqual(error["interface"], 0.003)
            self.assertLessEqual(error["pooled"], 0.003)
