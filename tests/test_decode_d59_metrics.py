from __future__ import annotations

import unittest

import numpy as np

from scripts.decode_d59 import screen
from scripts.decode_d59.audio import compare, describe, without_new_pause
from scripts.decode_d59.contract import ORDER, protocol
from scripts.decode_d59.metrics import assess, disposition
from scripts.reasoning_audio_repair.common import sha


def fixture():
    order = ["control", "control", "tiles", "tiles", "control", "tiles", "control", "control", "tiles"]
    rows, evidence = [], []
    for i, name in enumerate(order):
        steps = [[t * 10**7 + 2_000_000, (t + 1) * 10**7] for t in range(69)]
        evidence.append(dict(index=i, variant=name, voice=dict(graph=dict(steps_ns=steps))))
        if i:
            latency = (1600 if name == "control" else 1500) * 10**6
            ns = dict(end_to_ready=latency, request_to_ready=latency - 200_000_000,
                      end_to_decision=1_200_000_000, request_to_decision=1_000_000_000, first_issued=341_000_000)
            rows.append(dict(index=i, variant=name, ns=ns))
    return dict(study="D56", matched=True, order=order, summary=dict(warm=rows), evidence=evidence)


def selected():
    return dict(route="clause", reason="clause", prefix_after=12, natural_after=34,
                prefix_sha256="a" * 64, natural_sha256="b" * 64, pieces_sha256=["a" * 64] * 5)


def measured():
    rows = []
    for i, name in enumerate(ORDER):
        ready = {"control": 1600, "tiles": 1500, "clause": 1230}[name] * 10**6
        rows.append(dict(index=i, variant=name, counts=dict(fallback=0, discarded_jobs=0, dropped_jobs=0,
                                                           rejected=0, false_previews=0, discarded_frames=0),
                         ns=dict(end_to_ready=ready, request_cpu=100, turn_cpu=100, end_to_last_release=2_000_000_000,
                                 projected_stall=0, stall_without_new_pause=0, max_full_tick_foreground=40,
                                 start_late_max=400)))
    return rows


def waveform(sizes, amplitude=0.005):
    parts = [np.full(size, amplitude, np.float32) for size in sizes]
    pcm = np.concatenate([chunk for part in parts for chunk in (part, np.zeros(4320, np.float32))][:-1])
    return pcm, [dict(frames=len(chunk), pcm=sha(chunk), leading_zeros=0) for chunk in parts]


class OptimisticTests(unittest.TestCase):
    def test_floor_and_overlap_use_only_available_prefix(self):
        result = screen(selected(), fixture(), protocol())
        self.assertTrue(result["passed"])
        first = result["pairs"][0]
        self.assertEqual(first["end_to_floor_ns"], 1_200_000_000)
        self.assertEqual(first["overlap_upper_ns"], 880_000_000)
        self.assertEqual(first["issue_lead_ns"], 221_000_000)
        self.assertEqual(first["voice_budget_vs_control_ns"], 960_000_000)
        self.assertEqual(first["voice_budget_vs_tiles_ns"], 880_000_000)

    def test_never_forecasts_missing_or_fallback(self):
        for index in (None, 0, 34, 35, True):
            note = selected() | dict(prefix_after=index, reason="missing", route="natural")
            result = screen(note, {}, protocol())
            self.assertFalse(result["passed"])
            self.assertFalse(result["pairs"])

    def test_no_actual_timing_when_approval_alone_exceeds_target(self):
        data = fixture()
        for row in data["summary"]["warm"]:
            row["ns"].update(end_to_decision=1_300_000_000, request_to_decision=1_100_000_000)
        result = screen(selected(), data, protocol())
        self.assertFalse(result["passed"])
        self.assertIn("relative_control", result["failed"])

    def test_invalid_counterbalance_or_overlap_raises(self):
        for change in ("index", "clock", "step"):
            data = fixture()
            if change == "index":
                data["summary"]["warm"][1]["index"] = 3
            elif change == "clock":
                data["summary"]["warm"][1]["ns"]["first_issued"] = 0
            else:
                data["evidence"][2]["voice"]["graph"]["steps_ns"][11] = [100, 2]
            with self.subTest(change=change), self.assertRaises(ValueError):
                screen(selected(), data, protocol())


class WaveTests(unittest.TestCase):
    def test_join_metrics_cover_both_pause_edges_and_no_extra_gap_stall(self):
        pcm, parts = waveform([10_000, 10_000, 20_000, 20_000, 20_000])
        result = describe(pcm, parts)
        self.assertEqual(len(result["joins"]), 4)
        self.assertEqual(result["frames"], 80_000 + 4 * 4320)
        self.assertAlmostEqual(result["joins"][0]["jump_in"], 0.005)
        self.assertAlmostEqual(result["joins"][0]["jump_out"], 0.005)
        self.assertAlmostEqual(result["joins"][0]["before_rms"], 0.005)
        releases = [10, 500_000_010, 500_000_011, 500_000_012, 500_000_013]
        self.assertEqual(without_new_pause(releases, parts), 83_333_334)

    def test_changed_tail_pcm_is_a_hard_error(self):
        before = describe(*waveform([50_000] * 4))
        after = describe(*waveform([25_000, 25_000, 50_000, 50_000, 49_999]))
        with self.assertRaises(ValueError):
            compare(before, after, protocol())

    def test_duration_limits_include_extra_pause(self):
        before = describe(*waveform([50_000] * 4))
        after = describe(*waveform([25_000, 25_000, 50_000, 50_000, 50_000]))
        result = compare(before, after, protocol())
        self.assertTrue(result["passed"])
        self.assertEqual(result["delta_frames"], 4320)
        longer = describe(*waveform([29_000, 29_000, 50_000, 50_000, 50_000]))
        self.assertFalse(compare(before, longer, protocol())["passed"])

    def test_seam_and_clipping_misses_are_retained(self):
        before = describe(*waveform([50_000] * 4))
        pcm, parts = waveform([25_000, 25_000, 50_000, 50_000, 50_000])
        pcm[24_999] = 1.1
        parts[0]["pcm"] = sha(pcm[:25_000])
        check = compare(before, describe(pcm, parts), protocol())
        self.assertFalse(check["passed"])
        self.assertIn("boundaries", check["failed"])
        self.assertIn("clipping", check["failed"])

    def test_changed_silence_nonfinite_wrong_length_and_pcm_corruption(self):
        for case in ("nan", "silence", "truncated", "extra", "byte"):
            pcm, parts = waveform([4000] * 4)
            if case == "nan":
                pcm[0] = np.nan
            if case == "silence":
                pcm[4000] = 0.1
            if case == "byte":
                pcm[0] += 0.1
            if case == "truncated":
                pcm = pcm[:-1]
            if case == "extra":
                pcm = np.append(pcm, np.float32(0))
            with self.subTest(case=case), self.assertRaises(ValueError):
                describe(pcm, parts)


class TimingTests(unittest.TestCase):
    def test_cold_outlier_stays_separate_and_tile_target_is_secondary(self):
        rows = measured()
        rows[0]["ns"]["end_to_ready"] = 8_000_000_000
        result = assess(rows, protocol())
        self.assertTrue(result["passed"])
        self.assertFalse(result["twenty_percent_vs_tiles"])
        self.assertEqual(result["p95_ns"]["control"]["end_to_ready"], 1_600_000_000)
        self.assertEqual(result["paired"]["control"]["median_delta_ns"], -370_000_000)

    def test_one_lost_triple_cannot_be_hidden(self):
        rows = measured()
        rows[3]["ns"]["end_to_ready"] = rows[2]["ns"]["end_to_ready"]
        result = assess(rows, protocol())
        self.assertFalse(result["passed"])
        self.assertIn("earlier_tiles", result["failed"])
        with self.assertRaises(ValueError):
            assess(rows[:-1], protocol())

    def test_sustained_costs_and_pacing_veto(self):
        for key, value in (("turn_cpu", 141), ("request_cpu", 201), ("projected_stall", 1),
                           ("stall_without_new_pause", 1), ("start_late_max", 80_000_001),
                           ("max_full_tick_foreground", 80_000_001), ("end_to_last_release", 2_080_000_001)):
            rows = measured()
            rows[3]["ns"][key] = value
            with self.subTest(key=key):
                self.assertFalse(assess(rows, protocol())["passed"])

    def test_discarded_preview_and_rejection_are_charged(self):
        attempts = [{"variant": "clause", "delivery": {"status": "blocked", "work": [
            dict(preview=True, released=False, discard_ns=4, generated_frames=501, wall_ns=7, thread_cpu_ns=2)]}},
                    {"variant": "clause", "selection": {"route": "natural", "reason": "changed"},
                     "delivery": {"status": "accepted", "work": []}}, {"variant": "control"}]
        result = disposition(attempts, 13)
        self.assertEqual([result[k] for k in ("planned", "attempted", "accepted", "rejected", "fallback",
                                              "unresolved", "discarded_frames", "waste_wall_ns")],
                         [13, 3, 1, 1, 1, 1, 501, 7])
