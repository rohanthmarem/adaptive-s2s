from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import decode_note_order as order
import decode_note_process_report as processes
import decode_note_report as report
import decode_note_serial as serial
import decode_note_study as study


def fixtures(spec, lock):
    rows = []
    for i, (duration, arm) in enumerate(spec["order"]):
        wall = 20 + (arm == "A")
        peak = 2048 if arm == "A" else 960
        rows.append(
            {
                "index": i,
                "duration": duration,
                "arm": arm,
                "registration": lock,
                "guard": {
                    "index": i,
                    "gb": 11.5,
                    "stop": None,
                    "returncode": 0,
                    "elapsed_s": wall,
                    "sampled_peak_mib": peak,
                    "min_free_swap_mib": 1024,
                    "swap_growth_mib": 0,
                },
                "stages": {stage: [j + 1, peak * 2**20] for j, stage in enumerate(report.EVENTS)},
                "files": spec["reference"].copy(),
                "shape": [80, 60001 if duration else 113977],
                "transcript": spec["transcript"],
                "word_count": spec["word_count"],
                "mel": "0" * 64,
            }
        )
    return rows


class Audit(unittest.TestCase):
    def setUp(self):
        self.spec = study.read(study.SPEC)
        self.rows = fixtures(self.spec, report.LOCK)

    def summary(self):
        return report.summarize(self.rows, self.spec, report.LOCK)

    def test_reports_complete_paired_samples_for_each_duration(self):
        summary = self.summary()
        self.assertTrue(summary["passed"])
        self.assertEqual(summary["unique_recordings"], 1)
        self.assertEqual(summary["prefix"]["pairs"], 2)
        self.assertEqual(summary["full"]["pairs"], 4)
        self.assertEqual(summary["full"]["median_paired_delta"]["wall_s"], -1)

    def test_changed_single_frame_or_probability_or_packet_rejects_parity(self):
        for key in ("mel", "transcript"):
            with self.subTest(key=key):
                self.rows = fixtures(self.spec, report.LOCK)
                self.rows[2][key] = "1" * 64
                self.assertFalse(self.summary()["passed"])
        self.rows = fixtures(self.spec, report.LOCK)
        self.rows[6]["files"]["s2b"] = "b" * 64
        self.assertFalse(self.summary()["passed"])

    def test_guard_and_order_fail_closed(self):
        for key, value in (
            ("gb", 10),
            ("swap_growth_mib", 8.1),
            ("sampled_peak_mib", 2850),
            ("stop", "pressure"),
            ("elapsed_s", 126),
        ):
            with self.subTest(key=key):
                self.rows = fixtures(self.spec, report.LOCK)
                self.rows[0]["guard"][key] = value
                with self.assertRaises(ValueError):
                    self.summary()
        self.rows = fixtures(self.spec, report.LOCK)
        self.rows[:2] = self.rows[:2][::-1]
        with self.assertRaises(ValueError):
            self.summary()
        self.rows.pop()
        with self.assertRaises(ValueError):
            self.summary()

    def test_serial_comparison_also_requires_half_prefix_memory(self):
        spec = study.read(order.SPEC)
        rows = fixtures(spec, report.ORDER_LOCK)
        self.assertTrue(report.summarize(rows, spec, report.ORDER_LOCK)["passed"])
        for r in rows:
            if r["duration"] and r["arm"] == "B":
                r["stages"]["finish"][1] = 1200 * 2**20
        self.assertFalse(report.summarize(rows, spec, report.ORDER_LOCK)["passed"])

    def test_time_regression_not_hidden_by_lower_memory(self):
        for row in self.rows:
            if row["arm"] == "B":
                row["guard"]["elapsed_s"] = 21.01
        self.assertFalse(self.summary()["passed"])

    def test_model_worker_requires_supervisor(self):
        with patch.dict(os.environ, DECODE_NOTE_PARENT="wrong"):
            for fn in (study.worker, order.worker):
                with self.assertRaisesRegex(SystemExit, "external guard"):
                    fn(0)


class ProcessAudit(unittest.TestCase):
    def setUp(self):
        self.spec = study.read(processes.trial.SPEC)
        self.rows = fixtures(self.spec, processes.LOCK)
        self.prior = {}
        for row in self.rows:
            duration = row["duration"]
            isolated = duration != 60 and row["arm"] == "B"
            if duration == 60:
                row["shape"] = [80, 6001]
            peak = row["stages"]["finish"][1]
            if isolated:
                row["asr_worker"] = {
                    "samples": duration * 16000 if duration else 18236246,
                    "stages": {
                        k: [i + 1, peak - 100]
                        for i, k in enumerate(("mel_start", "mel_end", "hash_end", "finish"))
                    },
                    "reaped_peak": peak - 100,
                }
                row["stages"] = {
                    k: [v[0], peak - 400]
                    for k, v in row["stages"].items()
                    if k not in ("mel_start", "mel_end", "hash_end")
                }
            row["guard"].update(
                processes=2 if isolated else 1,
                concurrent_parent_bytes=100 if isolated else 0,
                peak_bytes=peak,
                sum_rss_bytes=peak - 10,
                rss_at_peak_bytes=[100, peak - 110] if isolated else [peak - 10],
            )
            self.prior[str(duration)] = {k: row[k] for k in processes.IDENTITY}

    def report(self):
        return processes.summarize(self.rows, self.spec, self.prior)

    def test_all_groups_pass_both_peak_metrics(self):
        result = self.report()
        self.assertTrue(result["passed"])
        self.assertEqual(result["sample_count"], 12)
        self.assertEqual(result["prefix"]["bounded_median"]["peak_mib"], 960)
        self.assertLess(result["prefix"]["bounded_median"]["simultaneous_peak_mib"], 960)

    def test_previous_identity_change_fails_even_if_paired_outputs_match(self):
        for row in self.rows:
            if row["duration"] == 600:
                row["mel"] = "f" * 64
        self.assertFalse(self.report()["exact"])

    def test_short_control_regression_fails_timing_gate(self):
        for row in self.rows:
            if row["arm"] == "B" and row["duration"] == 60:
                row["guard"]["elapsed_s"] = 21.05
        self.assertFalse(self.report()["wall"])

    def test_cannot_drop_parent_memory_or_understate_peak(self):
        for key, value in (
            ("peak_bytes", 100),
            ("concurrent_parent_bytes", 0),
            ("processes", 1),
            ("sum_rss_bytes", 100),
        ):
            with (
                self.subTest(key=key),
                patch.dict(self.rows[0]["guard"], {key: value}),
                self.assertRaises(ValueError),
            ):
                self.report()

    def test_unregistered_worker_and_missing_short_control_fail(self):
        with (
            patch.dict(self.rows[8], {"asr_worker": self.rows[0]["asr_worker"]}),
            self.assertRaises(ValueError),
        ):
            self.report()
        self.rows.pop()
        with self.assertRaises(ValueError):
            self.report()


class SerialNote(unittest.TestCase):
    def test_mono_uses_the_original_buffer(self):
        values = np.arange(80, dtype=np.float32)
        with patch.object(serial.sf, "read", return_value=(values, 16000)):
            self.assertIs(serial.mono(Path("x")), values)

    def test_non_native_stereo_mix_and_sample_rate(self):
        audio = np.array([[0.125, 0.875], [-0.75, 0.25]], dtype=np.float32)
        with (
            patch.object(serial.sf, "read", return_value=(audio, 44100)),
            patch.object(serial.soxr, "resample") as resample,
        ):
            serial.mono(Path("x"))
        waveform, rate, target = resample.call_args.args
        self.assertEqual((rate, target), (44100, 16000))
        self.assertTrue(np.array_equal(waveform, np.array([0.5, -0.25], dtype=np.float32)))

    def test_outputs_preflight_before_any_model_or_write(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder) / "preserve"
            base.with_suffix(".s2n").write_bytes(b"original")
            command = [
                "decode_note_serial",
                "missing.wav",
                "--encoder",
                "e",
                "--event-head",
                "f",
                "--out",
                str(base),
            ]
            with (
                patch.object(sys, "argv", command),
                patch.object(serial, "NoteASR") as recognizer,
                patch.object(sys, "stderr"),
                self.assertRaises(SystemExit),
            ):
                serial.main()
            recognizer.assert_not_called()
            self.assertEqual(base.with_suffix(".s2n").read_bytes(), b"original")
            self.assertEqual(len(list(Path(folder).iterdir())), 1)


if __name__ == "__main__":
    unittest.main()
