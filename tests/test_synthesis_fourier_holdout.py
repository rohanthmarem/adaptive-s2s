from __future__ import annotations

import json
import math
import tempfile
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.synthesis_fourier_holdout import render, score, study, timing
from scripts.synthesis_margin import cases, metrics
from scripts.synthesis_margin.plan import ASR_LIMITS, SEED, WAVE_LIMITS
from scripts.synthesis_margin.render import audio_hash


class HeldPopulation(unittest.TestCase):
    def test_inserted_control_preserves_old_presentation_order_and_cold_pairing(self):
        blocks = list(study.schedule())
        self.assertEqual(len(blocks), 72)
        self.assertEqual(len(list(study.jobs())), 292)
        for old, new in zip(cases.schedule("reserved", "crop"), blocks, strict=True):
            self.assertEqual((new.positions, new.cold, new.repeat, new.group),
                             (old.positions, old.cold, old.repeat, old.group))
            restored = tuple("crop" if a == "candidate" else a for a in new.arms if a != "whole")
            self.assertEqual(restored, old.arms)
            reverse = next(x for x in blocks if x.group == new.group and x.repeat == (new.repeat ^ 1))
            self.assertEqual(reverse.arms, new.arms[::-1])
            self.assertEqual(reverse.positions, new.positions[::-1])
        self.assertEqual(Counter((x.group, x.cold) for x in blocks), {(g, i): 2 for g in range(12) for i in range(3)})
        for arm in study.ARMS:
            self.assertEqual(Counter(x.arms.index(arm) for x in blocks), dict.fromkeys(range(4), 18))
            if arm != "candidate":
                self.assertEqual(sum(x.arms.index(arm) < x.arms.index("candidate") for x in blocks), 36)

    def test_prior_overlap_is_reported_separately_at_three_granularities(self):
        first = cases.say("a", 1, "One.", "Two!")
        second = cases.say("b", 1.1, "1 two.")
        third = cases.say("a", 1, "1", "two")
        result = study.intersections([[first]], {"earlier": [[second]], "matched": [[third]]})
        self.assertEqual(result["earlier"]["whole_reply"]["shared"], 1)
        self.assertEqual(result["earlier"]["phrase"]["shared"], 0)
        self.assertEqual(result["matched"]["phrase"]["shared"], 2)
        self.assertEqual(result["earlier"]["voice_speed_and_ordered_phrases"]["shared"], 0)
        self.assertEqual(result["matched"]["voice_speed_and_ordered_phrases"]["shared"], 1)

    def test_audio_and_records_are_both_bound_by_the_seal(self):
        job = dict(kind="block", repeat=0, positions=[0])
        with tempfile.TemporaryDirectory() as base, patch.object(study, "jobs", return_value=[("one", job)]):
            path = Path(base) / "one"
            path.mkdir()
            (path / "job.json").write_text(json.dumps(job | dict(identity="frozen")))
            (path / "record.json").write_text("{}")
            archive = path / "turn0.npz"
            archive.write_bytes(b"first")
            before = study.seal(Path(base), "frozen")
            self.assertEqual((before["jobs"], before["archives"]), (1, 1))
            archive.write_bytes(b"replacement")
            after = study.seal(Path(base), "frozen")
            self.assertEqual(before["jobs_sha256"], after["jobs_sha256"])
            self.assertNotEqual(before["archives_sha256"], after["archives_sha256"])
            with self.assertRaises(ValueError):
                study.seal(Path(base), "other")
            archive.unlink()
            with self.assertRaises(FileNotFoundError):
                study.seal(Path(base), "frozen")


class TailAndIntegrity(unittest.TestCase):
    def test_all_paired_trials_survive_scoring_and_changed_inputs_are_rejected(self):
        def measured(folder, name):
            repeat, group, arm = name.split("-")
            value = 8.0 if arm == "candidate" else 10.0

            def turn(index):
                raw = dict(head=0, tail=0, fallback=None, frames=31 + index)
                audit = dict(engine_speed=1, input_sha256=f"{group}-{index}", sizes=[20], raw_sha256=["x"],
                             events=[raw] if arm in ("whole", "candidate") else [])
                return dict(audit=audit, timing=dict.fromkeys((*timing.parent.WARM, *timing.parent.COLD), value))

            setup = dict(wall_ms=2, cpu_ms=1)
            return dict(cold=turn((int(group) + int(repeat) + 1) % 3), warm={str(i): turn(i) for i in range(3)},
                        setup=setup, preparation=setup | dict(packed_bytes=0), threads=dict(active=1), max_rss_mib=1)

        with patch.object(score.frozen, "read", side_effect=measured):
            warm, cold, observed, costs = score.ledger(None)
        self.assertEqual((len(warm), len(cold), len(observed)), (216, 72, 144))
        self.assertEqual(costs["candidate"]["warm"]["graph_calls"], 216)
        dispatch = score.routes(observed)["strata"]
        self.assertEqual(dispatch["short"]["direct_calls_by_dilation"]["1"], 12)
        self.assertEqual(dispatch["statement"]["direct_calls_by_dilation"]["1"], 0)
        result = timing.compare(warm, cold, "whole")
        for key, data in result["timings"].items():
            self.assertEqual(data["pairs"], 72 if key in timing.parent.COLD else 216)
            self.assertEqual(data["p95_ratio"], 0.8)
            self.assertEqual(data["ratio_95"], [0.8, 0.8])
            self.assertEqual(data["subsets"]["trial_first"]["pairs"], data["pairs"] // 2)

        def corrupt(folder, name):
            row = measured(folder, name)
            if name.endswith("candidate"):
                row["cold"]["audit"]["input_sha256"] = "unexpected"
            return row

        with patch.object(score.frozen, "read", side_effect=corrupt), self.assertRaises(ValueError):
            score.ledger(None)

    def test_tail_of_paired_changes_and_change_in_tails_are_distinct(self):
        observations = [(0, 100, 50), (0, 5, 5), (1, 20, 90), (1, 5, 6)]
        result = timing.tails(observations, draws=333)
        self.assertEqual(result["p95_difference_ms"], -10)
        self.assertEqual(result["p95_ratio"], 0.9)
        self.assertEqual(result["paired_delta_p95_ms"], 70)
        self.assertEqual((result["slower"], result["tied"]), (2, 1))
        draws = np.random.default_rng(SEED).integers(0, 2, size=(333, 2))
        values = []
        for groups in draws:
            records = [row for group in groups for row in observations if row[0] == group]
            values.append(metrics.p95([v[2] for v in records]) / metrics.p95([v[1] for v in records]))
        self.assertEqual(result["p95_ratio_95"], np.quantile(values, [0.025, 0.975]).round(6).tolist())

    def test_nearest_rank_and_invalid_or_missing_pairs(self):
        data = [(i // 10, 10, (i + 1) * 2) for i in range(20)]
        self.assertEqual(timing.tails(data, draws=20)["p95_ratio"], 3.8)
        for bad in ([], data[:-1], [(1, float("nan"), 5)], [(1, 1, 0)]):
            with self.assertRaises(ValueError):
                timing.tails(bad, draws=5)

    def test_tail_stop_is_separate_from_every_regression(self):
        results = {name: dict(timings={key: dict(p95_ratio=1.05, ratio=0.83, subsets={})
                                       for key in ("first_ms", "full_ms", "cpu_ms")})
                   for name in study.ARMS[:-1]}
        results["fused"]["timings"]["first_ms"]["p95_ratio"] = 1.25
        self.assertEqual(timing.tail_failures(results), [])
        self.assertEqual(len(timing.regressions(results)), 9)
        results["whole"]["timings"]["cpu_ms"]["p95_ratio"] = 1.050001
        self.assertEqual(timing.tail_failures(results), ["whole.cpu_ms.p95"])

    def test_speed_quality_and_denominator_regressions_are_separable(self):
        panel = dict(model_calls=3, replies=2, words=10, edge_words=6)
        wave = WAVE_LIMITS | dict(cases=3, returned_comparisons=2, minimum_finite_snr_db=75,
                                  minimum_returned_snr_db=75, changed_returned_sizes=0,
                                  changed_raw_sizes=0, changed_trimmed_sizes=0)
        asr = ASR_LIMITS["reserved"] | dict(words=10, edge_words=6)
        self.assertEqual(score.quality_failures(wave, asr, panel), [])
        wave.update(cases=2, minimum_returned_snr_db=74.9999, changed_trimmed_sizes=1)
        asr.update(upper_extra_errors_per_word=0.031, edge_words=5)
        self.assertCountEqual(score.quality_failures(wave, asr, panel), [
            "missing_waveforms", "minimum_returned_snr_db", "changed_trimmed_sizes",
            "upper_extra_errors_per_word", "missing_words",
        ])

    def test_returned_pcm_comparison_never_pads_or_aligns_audio(self):
        pcm = np.asarray([1.0, -1.0] * 24, dtype="f")
        self.assertIsNone(score.returned_snr(pcm, pcm))
        self.assertAlmostEqual(score.returned_snr(pcm, np.zeros_like(pcm)), 0)
        self.assertAlmostEqual(score.returned_snr(pcm, pcm * 0.5), 10 * math.log10(4))
        with self.assertRaises(ValueError):
            score.returned_snr(pcm, pcm[1:])


class LatchingVoice:
    def __init__(self):
        self.release = Event()
        self.tts = SimpleNamespace(_load=lambda: SimpleNamespace(sess=self))
        self.phrases = []
        self.fresh = np.arange(5, dtype="f")

    def run(self):
        if not self.release.wait(2):
            raise RuntimeError("Missed cancellation")
        return np.empty(0, dtype="f")

    def cancel(self):
        self.release.set()

    def synthesize(self, text):
        self.phrases.append(text)
        return self.run() if text == cases.INTERRUPT else self.fresh


class ControllerCancellation(unittest.TestCase):
    def test_controller_never_publishes_lost_generation_or_runs_queued_stale_work(self):
        with ThreadPoolExecutor(max_workers=1) as pool:
            for mode in study.RULES["cancellation"]["modes"]:
                voice = LatchingVoice()
                result = render.Interruption(voice, audio_hash(voice.fresh), mode, 5).run(pool)
                self.assertTrue(result["active"] and result["recovered"])
                self.assertEqual(result["cancel_calls"], 1)
                self.assertEqual(voice.phrases, [cases.INTERRUPT, study.RECOVERY])
                self.assertEqual(result["stale_publications"] + result["queued_stale_starts"], 0)
                self.assertGreater(result["replacement_ms"], 0)
                if mode != "direct_cancel":
                    self.assertGreaterEqual(result["replacement_ms"], result["idle_ms"])

    def test_early_exit_stale_start_and_lost_recovery_each_fail(self):
        rows = [dict(mode=kind, delay_ms=delay, active=True, cancel_calls=1, stale_returns=1, recovered=True,
                     fresh_publications=1, idle_ms=2, replacement_ms=90, stale_samples=0, stale_publications=0,
                     raw_stale_samples=0, queued_stale_starts=0)
                for kind in study.RULES["cancellation"]["modes"] for delay in cases.DELAYS_MS]
        with self.assertRaises(ValueError):
            score.summarize_interruptions(rows[1:])
        control = score.summarize_interruptions(rows)
        rows[0].update(active=False)
        rows[4].update(queued_stale_starts=1, idle_ms=18)
        rows[-1].update(recovered=False, stale_publications=1, raw_stale_samples=7)
        failures = score.interruption_failures(dict(accelerate=control, candidate=score.summarize_interruptions(rows)))
        self.assertCountEqual([x.split(".")[-1] for x in failures],
                              ["bad_triggers", "max_interrupt_overhead_ms", "queued_stale_starts",
                               "changed_recoveries", "stale_publications", "raw_stale_samples"])
