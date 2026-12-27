import sys
import unittest
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from reasoning_gap_external_audio import PACKET, POST, causal_16k, waveform
from reasoning_gap_external_gate import control_waits, schedule
from reasoning_gap_external_run import original_timing
from reasoning_gap_external_smart import infer
from reasoning_gap_external_store import Timing, histogram
from reasoning_gap_trigger import stream, track


def clip(audio, rate=16000):
    return SimpleNamespace(audio=audio.tobytes, samples=len(audio), rate=rate)


def replay(activity, model):
    audio = np.arange(len(activity) * PACKET, dtype=np.float32)
    return infer(audio, activity, model, defaultdict(list))


class AudioChecks(unittest.TestCase):
    def test_wall_cost_omits_tail_and_partial_acoustic_ticks(self):
        times = {
            "silero": [10] * 7 + [100] * 3,
            "encoder": [10, 20, 400, 800],
            "smart_check": [5, 6, 7],
        }
        trace = {"smart_calls": [[0, 6], [0, 7], [0, 8]]}
        observed = original_timing(times, trace, 7)
        self.assertEqual(observed["silero"]["total_ns"], 70)
        self.assertEqual(observed["encoder"]["total_ns"], 30)
        self.assertEqual(observed["smart_check"]["total_ns"], 11)

    def test_pcm16_and_float32_inputs_preserve_samples_and_complete_packets_only(self):
        pcm = np.arange(-8193, 2645, dtype="<i2")
        original = pcm.astype("<f4") / np.float32(32768)
        for value in (pcm, original):
            dry = waveform(clip(value), postroll=0)
            full = waveform(clip(value))
            np.testing.assert_array_equal(dry, original[: len(dry)])
            np.testing.assert_array_equal(full[: len(original)], original)
            self.assertTrue((full[len(original) :] == 0).all())
            self.assertEqual(len(dry), len(original) // 512 * 512)
            self.assertEqual(len(dry) + POST, len(full))
        modified = original.copy()
        modified[123] = np.nan
        with self.assertRaises(ValueError):
            waveform(clip(modified))

    def test_causal_resample_clock_group_delay_and_no_suffix_lookahead(self):
        rng = np.random.default_rng(8)
        original = rng.normal(size=24577).astype(np.float32)
        full = causal_16k(original)
        for prefix in [767, 768, 769, 1536, 9950, 24001]:
            part = causal_16k(original[:prefix])
            np.testing.assert_array_equal(part, full[: prefix * 2 // 3])
        pulse = np.zeros(24000, np.float32)
        pulse[600] = 1
        signal = causal_16k(pulse)
        self.assertEqual(np.argmax(signal), 410)
        self.assertTrue((signal[:400] == 0).all())
        changed = original.copy()
        changed[7680:] *= -11
        np.testing.assert_array_equal(
            waveform(clip(original, 24000))[:5120],
            waveform(clip(changed, 24000))[:5120],
        )

    def test_lowpass_passband_and_rejected_alias(self):
        t = np.arange(24000) / 24000
        tones = [np.sin(2 * np.pi * f * t).astype(np.float32) for f in (1000, 10500)]
        levels = [np.std(causal_16k(y)[100:]) for y in tones]
        self.assertAlmostEqual(levels[0], 2**-0.5, delta=0.005)
        self.assertLess(levels[1], 0.005)

    def test_live_smart_rechecks_and_single_check_share_the_first_224ms_cut(self):
        windows = []

        def model(signal):
            windows.append((int(signal[0]), int(signal[-1]) + 1))
            return 0.49 if len(windows) == 1 else 0.51

        output = replay([1] * 4 + [0] * 20, model)
        self.assertEqual(windows, [(0, 11 * PACKET), (0, 15 * PACKET)])
        self.assertEqual(output["first_checks"], [11])
        self.assertEqual(output["matched_p"], [0.49])
        self.assertEqual(output["releases_ms"], {"smart": [15 * 32], "smart_once": []})

    def test_smart_timeout_and_minimal_voice(self):
        output = replay([1] * 4 + [0] * 100, lambda _: 0)
        self.assertEqual(output["releases_ms"]["smart"], [(4 + 95) * 32])
        self.assertEqual(output["releases_ms"]["smart_once"], [(4 + 94) * 32])
        absent = replay([1] * 3 + [0] * 100, lambda _: 1)
        self.assertEqual(absent["first_checks"], [])
        self.assertEqual(absent["matched_p"], [])

    def test_resumption_wins_on_deadline(self):
        activity = [1] * 4 + [0] * 18 + [1] * 4 + [0] * 19
        events, limits, _ = track(activity)
        waits = control_waits(events)
        self.assertEqual(waits["fixed_608"], [19, 19])
        self.assertEqual(waits["short"], [31, 31])
        actual = schedule([e.stop for e in events], limits, waits["fixed_608"])
        self.assertEqual(actual, [45 * 32])
        self.assertEqual(actual, [32 * t for t in stream(activity, lambda _: 19)])

    def test_new_burst_has_an_independent_context_under_matched_control(self):
        windows = []

        def model(signal):
            windows.append(len(signal))
            return 0

        output = replay([1] * 4 + [0] * 9 + [1] * 5 + [0] * 7, model)
        self.assertEqual(output["first_checks"], [11, 25])
        self.assertEqual(output["matched_p"], [0, 0])
        self.assertEqual(len(windows), 3)
        self.assertLess(windows[-1], windows[-2])

    def test_timing_merge_counts_every_packet_including_long_tail(self):
        timing = Timing()
        timing.add({"gate": histogram([1000] * 95)})
        timing.add({"gate": histogram([9000] * 4 + [200000])})
        stats = timing.stats()["gate"]
        self.assertEqual(stats["n"], 100)
        self.assertEqual(stats["p95_us_floor"], 1)
        self.assertEqual(stats["p99_us_floor"], 9)
        self.assertEqual(stats["peak_ms"], 0.2)
