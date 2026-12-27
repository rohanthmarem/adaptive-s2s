from __future__ import annotations

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.synthesis_fast.guard import Sample
from scripts.synthesis_fourier import probe
from scripts.synthesis_fourier.guard import reason
from scripts.synthesis_fourier.render import validate_pack
from scripts.synthesis_fourier.score import quality_failures, time_failures
from scripts.synthesis_fourier.study import (
    ARMS, CLOCKS, DILATIONS, LIMITS, RULES, dispatch, jobs, routing, schedule, seal,
)
from scripts.synthesis_margin.plan import ASR_LIMITS, SPEED_LIMITS, WAVE_LIMITS


class FrequencyConvention(unittest.TestCase):
    def test_reversed_kernel_and_all_valid_samples_match_direct_cross_correlation(self):
        rng = np.random.default_rng(413)
        config = RULES["transform"]
        n, width, pad = config["n"], config["valid"], config["left_pad"]
        for dilation in DILATIONS:
            weights = rng.normal(size=11)
            spectrum = np.conjugate(np.fft.rfft(weights, n=n))
            for length in (1, 2, 21, 22, 23, 65, 171, 329):
                signal = rng.normal(size=length)
                output = np.full_like(signal, np.nan)
                for r in range(min(length, dilation)):
                    lane = signal[r::dilation]
                    padded = np.pad(lane, (pad, n))
                    for j in range(0, len(lane), width):
                        data = padded[j:j + n]
                        y = np.fft.irfft(np.fft.rfft(data) * spectrum, n=n)
                        take = min(width, len(lane) - j)
                        output[r::dilation][j:j + take] = y[:take]
                expanded = np.zeros(1 + 10 * dilation)
                expanded[::dilation] = weights
                original = np.correlate(np.pad(signal, 5 * dilation), expanded, mode="valid")
                np.testing.assert_allclose(output, original, rtol=0, atol=2e-13)

    def test_real_block_matrices_preserve_complex_channel_mixing(self):
        rng = np.random.default_rng(844)
        w = rng.normal(size=(5, 4, 11))
        x = rng.normal(size=(4, 7, 32))
        expected = np.stack([np.einsum("cqt,oct->oq", x[..., j:j + 11], w) for j in range(22)], axis=-1)
        xbins = np.fft.rfft(x, axis=-1)
        filters = np.conjugate(np.fft.rfft(w, n=32, axis=-1))
        states = np.empty((5, 7, 17), dtype=np.complex128)
        for k in range(17):
            z, v = filters[..., k], xbins[..., k]
            if k in (0, 16):
                states[..., k] = z.real @ v.real
            else:
                matrix = np.block([[z.real, -z.imag], [z.imag, z.real]])
                a, b = np.split(matrix @ np.concatenate([v.real, v.imag]), 2)
                states[..., k] = a + 1j * b
        np.testing.assert_allclose(np.fft.irfft(states, axis=-1)[..., :22], expected, rtol=0, atol=1e-13)

    def test_oracle_checks_original_edges_per_dilation_and_channel(self):
        x = np.zeros((1, 128, 23), dtype="f")
        x[0, 6, :] = np.arange(23, dtype="f")
        weights = np.zeros((128, 128, 11), dtype="f")
        weights[24, 6, 7] = -2
        bias = np.full(128, 0.5, dtype="f")
        for d in DILATIONS:
            values = probe.oracle(x, weights, bias, d, [0, 2, 20, 22])
            self.assertEqual(values.shape, (128, 4))
            np.testing.assert_array_equal(values[24], [0.5 - 4 * d, 0.5 - 2 * (2 + 2 * d),
                                                       0.5 - 44 if d == 1 else 0.5, 0.5])
            np.testing.assert_array_equal(values[8], [0.5] * 4)


class Routing(unittest.TestCase):
    def grid(self):
        return [dict(length=n, dilation=d, direct=dict.fromkeys(CLOCKS, 1.0),
                     fourier=dict.fromkeys(CLOCKS, 0.75 if n >= 3000 else 1.1))
                for n in RULES["kernel"]["lengths"] for d in DILATIONS]

    def test_slow_dilation_or_larger_shape_falls_back_before_rendering(self):
        rows = self.grid()
        self.assertEqual(routing(rows), {"1": 3841, "3": 3841, "5": 3841})
        for row in rows:
            if row["dilation"] == 3 and row["length"] == 18001:
                row["fourier"]["cpu_ms"] = 1.02
            if row["dilation"] == 5:
                row["fourier"]["wall_ms"] = 0.96
        self.assertEqual(routing(rows), {"1": 3841, "3": 25201, "5": 0})
        with self.assertRaises(ValueError):
            routing(rows[:-1])
        self.assertTrue(dispatch(3841, 3841))
        self.assertFalse(dispatch(3840, 3841))
        self.assertFalse(dispatch(36001, 0))

    def test_cold_preparation_covers_only_active_dilations(self):
        shape = RULES["hypothesis"]
        thresholds = {"1": 1921, "3": 0, "5": 8401}
        data = [dict(dilation=int(d), bytes=62 * 128**2 * 4 if thresholds[d] else 0)
                for d, total in shape["dilations"].items() for _ in range(total)]
        validate_pack(data, thresholds)
        data[-1]["bytes"] = 0
        with self.assertRaises(ValueError):
            validate_pack(data, thresholds)
        self.assertEqual(62 * 128**2 * 4 * 12, shape["additional_weight_bytes_including_direct_fallback"])


class DevelopmentPanel(unittest.TestCase):
    def test_each_turn_has_two_fresh_launches_and_balanced_control_order(self):
        blocks = list(schedule())
        self.assertEqual(len(blocks), 30)
        self.assertEqual(len(list(jobs())), 124)
        self.assertEqual(Counter((b.group, b.cold) for b in blocks), {(i, j): 2 for i in range(5) for j in range(3)})
        for arm in ARMS[:-1]:
            self.assertEqual(sum(b.arms.index(arm) < b.arms.index("candidate") for b in blocks), 15)
        for block in blocks:
            self.assertIn(block.group, range(5))
            self.assertCountEqual(block.arms, ARMS)
            self.assertCountEqual(block.positions, (0, 1, 2))
            reverse = next(b for b in blocks if b.group == block.group and b.repeat == (block.repeat ^ 1))
            self.assertEqual(reverse.arms, block.arms[::-1])
            self.assertEqual(reverse.positions, block.positions[::-1])

    def test_failed_requests_or_changed_measurements_cannot_pass_seal(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            for label, job in jobs():
                target = path / label
                target.mkdir()
                (target / "job.json").write_text(json.dumps(job | dict(identity="pinned")))
                (target / "record.json").write_text("{}")
            before = seal(path, "pinned")
            self.assertEqual(before["jobs"], 124)
            with self.assertRaises(ValueError):
                seal(path, "new")
            record = path / "0-2-whole" / "record.json"
            record.write_text('{"changed":true}')
            self.assertNotEqual(before, seal(path, "pinned"))
            record.unlink()
            with self.assertRaises(FileNotFoundError):
                seal(path, "pinned")

    def test_snr_and_length_and_cpu_are_independent_gates(self):
        acoustic = WAVE_LIMITS | dict(cases=22, minimum_finite_snr_db=75, minimum_finite_snr_vs_whole_db=76, changed_sizes=0)
        transcript = ASR_LIMITS["development"] | dict(words=129, edge_words=44)
        cancelled = dict(max_interrupt_ms=1, changed_recoveries=0, stale_samples=0)
        self.assertEqual(quality_failures(acoustic, transcript, cancelled, cancelled), [])
        acoustic["changed_sizes"] = 1
        acoustic["minimum_finite_snr_vs_whole_db"] = 74
        self.assertCountEqual(quality_failures(acoustic, transcript, cancelled, cancelled),
                              ["changed_sizes", "minimum_finite_snr_vs_whole_db"])
        results = {arm: dict(
            timings={key: dict(ratio=v, ratio_95=[0.65, 0.98]) for key, v in limits.items()},
            order={"reversed": dict(first_ms=0.99, cpu_ms=0.99)}, stratum={"multi": dict(first_ms=0.99, cpu_ms=0.99)},
        ) for arm, limits in SPEED_LIMITS.items()}
        results["whole"] = dict(timings=dict(cpu_ms=dict(ratio=1.01), first_ms=dict(ratio=0.8)))
        self.assertEqual(time_failures(results), ["whole.cpu_ms"])
        results["whole"]["timings"]["cpu_ms"]["ratio"] = 0.92
        self.assertEqual(time_failures(results), [])


class ResourceChecks(unittest.TestCase):
    def test_rolling_low_and_launch_backing_and_combined_cap_are_distinct(self):
        state = Sample(10.2, 1130, 3000, 24, 1)
        self.assertIsNone(reason(state, 24, 3000, 820, True, 5.4))
        self.assertEqual(reason(state, 24, 2999.99, 820, False, 6), "swap_growth")
        self.assertEqual(reason(state, 24, 3000, LIMITS["combined_cap_mib"], False, 6), "combined_memory")
        self.assertEqual(reason(state, 23, 3000, 820, False, 6), "swapouts")
        self.assertEqual(reason(state, 24, 3000, 820, True, 5.29), "file_backing")
        self.assertIsNone(reason(state, 24, 3000, 820, False, 5.29))
