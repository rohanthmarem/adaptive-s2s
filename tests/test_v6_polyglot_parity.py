import json
import unittest
from unittest.mock import patch

import numpy as np
import torch

from adaptive_s2s import polyglot as poly
from adaptive_s2s.polyglot_mel import StreamMel
from scripts import v6_polyglot_parity as parity


class ParityTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(296109)
        torch.set_num_threads(1)
        self.thresholds = json.loads(parity.inputs.PLAN.read_bytes())["parity"]
        self.spec = poly.Geometry(width=16, heads=2, depth=3, taps=(1, 2, 3), limit=100, rank=2)
        self.teacher = poly.Encoder(self.spec).eval().requires_grad_(False)
        self.weights = {
            k: torch.randn_like(v) * 0.01
            for k, v in poly.convert(self.teacher).named_parameters()
            if v.requires_grad
        }
        self.x = torch.randn(2, 48, 80)

    def test_frontend_matches_independent_dft_past_and_restart(self):
        filters = np.random.default_rng(43).uniform(0, 0.01, (80, 201)).astype(np.float32)
        x, record = parity.signals(StreamMel(filters), self.thresholds)
        self.assertEqual(tuple(x.shape), (2, 128, 80))
        self.assertLess(record["reference"], 1e-5)
        self.assertEqual(record["future"], 0.0)
        self.assertEqual(record["reset"], 0.0)
        self.assertTrue(torch.isfinite(x).all())

    def test_refuse_full_turn_normalizer(self):
        class PeakLeak(StreamMel):
            def __call__(self, pcm, state=None):
                x, state = super().__call__(pcm, state)
                return x + float(pcm[-1]), state

        with self.assertRaises(ValueError):
            parity.signals(PeakLeak(np.ones((80, 201), np.float32)), self.thresholds)

    def test_per_tap_difference_rejects_partial_nonfinite_and_excess(self):
        for bad in (self.x[..., 0], self.x[:1], self.x * float("nan"), self.x + 1):
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                parity.gaps((self.x,), (bad,), 0.003)
        with self.assertRaises(ValueError):
            parity.gaps((self.x, self.x), (self.x,), 0.003)
        with self.assertRaises(ValueError):
            parity.gaps((), (), 0.003)

    def test_fused_unfused_reloaded_and_double_without_teacher_mutation(self):
        gold = self.teacher(self.x)
        for precision in (torch.float32, torch.float64):
            record = parity.compare(self.teacher, self.weights, self.x, precision, self.thresholds)
            self.assertEqual(
                set(record),
                {"merged", "online", "reset", "future", "prefix", "padding", "reload", "split"},
            )
            self.assertEqual(record["future"], [0.0, 0.0, 0.0])
            self.assertEqual(record["reload"], [0.0, 0.0, 0.0])
            for values in record.values():
                self.assertLess(max(values), 0.003 if precision == torch.float32 else 1e-7)
        for left, right in zip(gold, self.teacher(self.x), strict=True):
            self.assertEqual(left.dtype, right.dtype)
            self.assertTrue(torch.equal(left, right))

    def test_unadapted_stream_also_must_pass(self):
        record = parity.compare(self.teacher, None, self.x, torch.float32, self.thresholds)
        self.assertLess(max(record["online"]), 0.003)
        self.assertEqual(record["reset"], [0.0] * 3)

    def test_padding_readout_for_teacher_and_student(self):
        for model in (self.teacher, poly.merge(poly.convert(self.teacher))):
            self.assertLess(max(parity.padded(model, self.x, 0.003)), 0.003)

    def test_future_leak_below_general_tolerance_is_rejected(self):
        forward = poly.Encoder.forward

        def leaky(model, x, lengths=None):
            taps = forward(model, x, lengths)
            return (taps[0] + x[:, -1, :1].unsqueeze(1) * 1e-5, *taps[1:])

        with patch.object(poly.Encoder, "forward", leaky), self.assertRaises(ValueError):
            parity.compare(self.teacher, self.weights, self.x, torch.float32, self.thresholds)

    def test_cache_length_is_checked_after_the_last_block(self):
        from dataclasses import replace

        model = poly.merge(poly.convert(self.teacher))

        def lost(x, state=None):
            z, out = poly.Encoder.step(model, x, state)
            return z, replace(out, frames=out.frames + 1) if out.frames == 24 else out

        with patch.object(model, "step", lost), self.assertRaises(ValueError):
            parity.online(model, self.x, 1)

    def test_reject_unknown_precision_and_zero_update(self):
        with self.assertRaises(ValueError):
            parity.compare(self.teacher, self.weights, self.x, torch.float16, self.thresholds)
        self.weights[next(iter(self.weights))].zero_()
        with self.assertRaises(ValueError):
            parity.compare(self.teacher, self.weights, self.x, torch.float32, self.thresholds)

    def test_small_padding_leak_rejected_even_within_shape_tolerance(self):
        forward = self.teacher.forward

        def leaky(x, lengths=None):
            taps = forward(x, lengths)
            if lengths is not None:
                taps[0][:, 0] += x[:, -1, :1] * 1e-6
            return taps

        with patch.object(self.teacher, "forward", leaky), self.assertRaises(ValueError):
            parity.padded(self.teacher, self.x, 0.003)

    def test_native_backend_has_single_thread_and_consistent_convolution(self):
        old = torch.backends.mkldnn.enabled
        try:
            parity.native_cpu()
            self.assertFalse(torch.backends.mkldnn.enabled)
            self.assertEqual(torch.get_num_threads(), 1)
        finally:
            torch.backends.mkldnn.enabled = old

    def test_real_hf_architecture_and_short_position_table(self):
        cfg = {
            "d_model": 16,
            "encoder_layers": 3,
            "encoder_attention_heads": 2,
            "encoder_ffn_dim": 64,
            "max_source_positions": 100,
            "num_mel_bins": 80,
        }
        record = parity.reference(self.teacher, cfg, self.x, 0.003)
        self.assertLess(max(record), 1e-5)
        self.assertEqual(self.teacher.embed_positions.weight.shape, (100, 16))
        with self.assertRaises(ValueError):
            parity.reference(self.teacher, {**cfg, "encoder_attention_heads": 4}, self.x, 0.003)


if __name__ == "__main__":
    unittest.main()
