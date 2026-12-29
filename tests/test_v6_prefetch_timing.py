import hashlib
import os
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import current_thread
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from inkling_duplex.endpoint_audio import EndpointAudio
from inkling_duplex.tone_reply import ToneReplies
from scripts import v6_phrase_timing as d27
from scripts import v6_prefetch_timing as timing
from scripts.v6_tone_generate import ToneGenerator
from scripts.v6_voice_timing import Probe
from tests.test_v6_tone_generate import PROMPT, STOPS, Text, checkpoint, numpy_backend
from tests.test_v6_tone_prefetch import Vocabulary
from tests.test_v6_voice_timing import FakeVoice


class PrefetchTimingTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, MLX_ENABLE_TF32="0"))
        backend = numpy_backend()
        backend["mlx.core"].async_eval = lambda *args: None
        self.enterContext(patch.dict(sys.modules, backend))
        self.folder = Path(self.enterContext(TemporaryDirectory())) / "timing"
        self.waves = [np.full(2048, (i + 1) / 16, np.float32) for i in range(10)]
        self.panel = tuple(
            d27.Clip(str(i), team, "m" + str(i), 0, len(self.waves[i]), d27.digest(self.waves[i], "<f4"))
            for i, team in enumerate(d27.TEAMS * 2)
        )
        self.plan = timing.schedule(self.panel)
        self.worker = self.enterContext(ThreadPoolExecutor(max_workers=1))
        self.owner = self.worker.submit(current_thread).result()
        self.text = Text()
        self.generator = ToneGenerator(SimpleNamespace(text=self.text), *checkpoint())
        self.agent = ToneReplies(
            self.worker, self, self.generator, lambda **kwargs: PROMPT, Vocabulary(),
            STOPS, "test", control="audio", audit=True,
        )
        self.raw = FakeVoice()
        self.probe = Probe(self.raw)
        self.probe.warm()
        self.clock = object()

    def take(self, samples, text):
        self.assertIs(current_thread(), self.owner)
        self.assertEqual(text, "Ready")
        self.assertEqual(len(samples), 2048)
        return self, "stream"

    def finish(self, tail):
        self.assertEqual(len(tail), 768)
        return np.array([[0, 0, 0, 0, 2, 0, 0, 0]], np.float32)

    def recognize(self, clock, pcm):
        self.assertIs(clock, self.clock)
        return EndpointAudio.capture(pcm, "Ready", []), {"max_push_s": 0.0}

    def trial(self, spec):
        return timing.measure(
            self.agent, self.owner, self.clock, self.probe, spec, self.waves[int(spec.clip.id)], self.recognize,
        )

    def rows(self):
        exemplars = {(t.cancel, t.arm): self.trial(t) for t in (self.plan[0], self.plan[1], *self.plan[-2:])}
        return [
            deepcopy(exemplars[t.cancel, t.arm]) | {"trial": asdict(t), "input_sha256": t.clip.pcm}
            for t in self.plan
        ]

    def test_exact_schedule_and_unique_intervals(self):
        self.assertEqual(len(self.plan), 44)
        self.assertEqual([t.arm for t in self.plan], list(timing.ABBA) * 11)
        self.assertEqual([t.clip for t in self.plan[:-4]], [c for c in self.panel for _ in range(4)])
        self.assertEqual([t.clip.id for t in self.plan[-4:]], ["0", "0", "5", "5"])
        self.assertEqual([t.cancel for t in self.plan], [False] * 40 + [True] * 4)
        for field, value in (("meeting", "m0"), ("id", "0"), ("pcm", self.panel[0].pcm), ("stop", 1)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                timing.schedule((*self.panel[:-1], replace(self.panel[-1], **{field: value})))
        with self.assertRaises(ValueError):
            timing.schedule(self.panel[::-1])

    def test_source_pin_refuses_modified_or_redirected_code(self):
        root = self.folder.parent
        source = root / "sample.py"
        source.write_bytes(b"x = 1\n")
        pins = {"sample.py": hashlib.sha1(b"blob 6\0x = 1\n", usedforsecurity=False).hexdigest()}
        self.assertEqual(timing.sources(root, pins)["sample.py"], d27.sha(b"x = 1\n"))
        source.write_bytes(b"x = 2\n")
        with self.assertRaisesRegex(ValueError, "source"):
            timing.sources(root, pins)
        source.unlink()
        (root / "other.py").write_bytes(b"x = 1\n")
        source.symlink_to(root / "other.py")
        with self.assertRaisesRegex(ValueError, "source"):
            timing.sources(root, pins)

    def test_full_synthetic_serving_loop_and_receipt_replay(self):
        guard = Mock()
        seal = timing.begin(self.folder, self.panel, {"synthetic": True})
        startup = {"setup_s": 0.5}
        final = timing.collect(self.folder, self.panel, seal, startup, self.trial, guard)
        report = timing.verify(self.folder, self.panel, seal, final)
        self.assertEqual(guard.call_count, 44)
        self.assertEqual(report["shared"], startup)
        self.assertEqual(report["eligible_inputs"], 10)
        self.assertEqual(report["first_use"]["full"]["reference"]["n"], 1)
        self.assertEqual(report["warm_pairs"], 19)
        self.assertEqual(report["warm"]["steady_step"]["delta"]["n"], 19)
        self.assertEqual(report["warm_abba_means"]["full"]["delta"]["n"], 9)
        self.assertEqual(report["first_decoded_input"], 0)
        self.assertAlmostEqual(
            report["first_reference_with_shared_setup_ms"]["full"],
            500 + report["first_use"]["full"]["reference"]["p50"],
        )
        self.assertEqual(report["outcomes"]["reference"]["submissions"], 60)
        self.assertEqual(report["outcomes"]["prefetch"]["submissions"], 80)
        self.assertFalse(report["device_playback"])
        self.assertIs(self.agent.generator, self.generator)
        self.assertEqual(len(self.text.slots), 44)
        self.assertTrue(all(ref() is None for ref in self.text.slots))
        self.assertEqual(len(self.raw.renders), 80)
        self.assertEqual(len(set(self.raw.renders)), 40)
        self.assertTrue(all(not thread.is_alive() for thread in self.raw.renders))
        self.assertEqual(len(report["cancellations"]), 4)
        for cut in report["cancellations"]:
            prefetch = cut["arm"] == "prefetch"
            self.assertTrue(cut["triggered"])
            self.assertEqual(cut["accepted_after_cut"], 0)
            self.assertEqual(cut["output_frames"], 0)
            self.assertEqual(cut["returned_events_after_cut"], 0 if prefetch else 1)
            self.assertEqual(cut["submitted_after_cut"], 0 if prefetch else 1)
            self.assertEqual(cut["skipped_submissions"], 2 if prefetch else 1)
            self.assertEqual(cut["skipped_accepted_tokens"], 2)
            self.assertEqual(cut["discarded_submissions"], 1)
        with self.assertRaises(FileExistsError):
            timing.begin(self.folder, self.panel, {})

    def test_reference_and_candidate_have_exact_pcm_and_correct_time_origins(self):
        a, b = map(self.trial, self.plan[:2])
        self.assertEqual(timing._identity(a), timing._identity(b))
        for row in (a, b):
            self.assertEqual(row["language"]["token_ids"], [42, 7, STOPS[0]])
            self.assertEqual(row["language"]["offer_positions"], [2, 3])
            self.assertEqual(row["nonquiet_index"], 2)
            values = timing.clocks(row)
            self.assertAlmostEqual(values["buffer_onset_estimate"], values["ready"] + 2 / 24000)
            self.assertAlmostEqual(values["with_asr_return_onset_estimate"], values["full"] + 2 / 24000)
            self.assertAlmostEqual(values["full"], row["asr_s"] + row["audio"]["recording_s"])
            self.assertLessEqual(values["with_asr_buffer_onset_estimate"], values["with_asr_return_onset_estimate"])
        self.assertEqual(timing.clocks(a)["residual_drain"], 0)
        self.assertEqual(timing.clocks(b)["residual_drain"], b["request"]["prefetch"]["drain_s"])
        self.assertGreaterEqual(timing.clocks(b)["terminal_step"], timing.clocks(b)["residual_drain"])

    def test_paired_tail_retains_outliers_with_exact_coordinates(self):
        points = [({"position": i}, 0.010, 0.008) for i in range(18)]
        points.extend([({"position": 18}, 0.010, 0.015), ({"position": 19}, 0.010, 0.040)])
        summary = timing._contrast(points)
        self.assertEqual(summary["delta"]["p50"], -2)
        self.assertEqual(summary["delta"]["p95"], 5)
        self.assertEqual(summary["delta"]["max"], 30)
        self.assertEqual(summary["higher"], 2)
        self.assertEqual(summary["largest_regressions"][0]["position"], 19)

    def test_rejects_wrong_owner_or_pcm_before_generation(self):
        with self.assertRaisesRegex(RuntimeError, "serving thread"):
            timing.measure(
                self.agent, current_thread(), self.clock, self.probe, self.plan[1], self.waves[0], self.recognize,
            )
        recognize = Mock()
        with self.assertRaisesRegex(ValueError, "waveform"):
            timing.measure(self.agent, self.owner, self.clock, self.probe, self.plan[0], self.waves[1], recognize)
        recognize.assert_not_called()
        self.assertEqual(self.text.model.calls, [])
        self.assertEqual(self.text.slots, [])

    def test_parity_gates_apply_to_both_repeats_and_every_chunk(self):
        original = self.rows()
        for slot, field, value in (
            (1, ("asr_sha256",), "different"),
            (1, ("request", "speech_sha256"), "changed"),
            (2, ("language", "token_ids", 1), 42),
            (2, ("language", "offer_positions", 0), 1),
            (3, ("audio", "pcm_sha256"), "mutated"),
            (3, ("audio", "voice", 0, "pcm_sha256"), "changed"),
            (2, ("audio", "voice", 1, "text_sha256"), "changed"),
            (1, ("audio", "voice", 0, "leading_zero_frames"), 0),
            (2, ("nonquiet_index",), 3),
            (0, ("estimated_nonquiet_s",), 3.5),
            (2, ("audio", "voice", 1, "nonquiet_index"), -1),
            (2, ("audio", "voice", 0, "assembled"), False),
            (2, ("request", "prefetch", "drained"), 0),
            (1, ("request", "prefetch", "pending"), 1),
            (0, ("delivery", "backpressure"), True),
            (0, ("events", 0, "active_s"), 10.0),
            (41, ("audio", "frames"), 1),
            (42, ("request", "generated_count"), 2),
            (43, ("cut", "submitted"), 0),
        ):
            with self.subTest(slot=slot, field=field):
                rows = original.copy()
                node = rows[slot] = deepcopy(original[slot])
                for key in field[:-1]:
                    node = node[key]
                node[field[-1]] = value
                with self.assertRaises(ValueError):
                    timing.summarize(self.panel, rows)

    def test_no_recognition_is_retained_and_never_scored_as_fast(self):
        self.recognize = Mock(side_effect=ValueError("No usable recognition for the recording"))
        rows = [self.trial(t) | {"trial": asdict(t)} for t in self.plan]
        summary = timing.summarize(self.panel, rows)
        self.assertEqual(summary["eligible_inputs"], 0)
        self.assertEqual(summary["outcomes"]["reference"]["no_recognition"], 20)
        self.assertFalse(any(c["triggered"] for c in summary["cancellations"]))
        self.assertEqual(summary["warm"], {})
        self.assertEqual(self.text.model.calls, [])

    def test_missing_or_reordered_rows_do_not_change_the_denominator(self):
        rows = self.rows()
        with self.assertRaises(ValueError):
            timing.summarize(self.panel, rows[:-1])
        rows[1], rows[3] = rows[3], rows[1]
        with self.assertRaisesRegex(ValueError, "order"):
            timing.summarize(self.panel, rows)

    def test_failed_first_recognition_does_not_hide_cold_decoder_cost(self):
        rows = self.rows()
        for i, trial in enumerate(self.plan):
            if trial.clip == self.panel[0]:
                rows[i] = {
                    "trial": asdict(trial), "status": "no_recognition", "input_sha256": trial.clip.pcm,
                    "asr_s": 0.5, "cpu_s": 0.25,
                }
        report = timing.summarize(self.panel, rows)
        self.assertEqual(report["first_decoded_input"], 1)
        self.assertEqual(report["warm_pairs"], 17)
        self.assertEqual(report["warm_abba_inputs"], 8)
        self.assertEqual(report["warm_abba_means"]["full"]["delta"]["n"], 8)

    def test_first_mismatch_stops_the_loop_and_preserves_both_trials(self):
        seal = timing.begin(self.folder, self.panel, {})
        a, b = map(self.trial, self.plan[:2])
        b["audio"]["pcm_sha256"] = "changed"
        trial = Mock(side_effect=[a, b])
        with self.assertRaisesRegex(ValueError, "parity"):
            timing.collect(self.folder, self.panel, seal, {}, trial, Mock())
        self.assertEqual(trial.call_count, 2)
        for name in ("00.result.json", "01.result.json", "01.failure.json"):
            self.assertTrue((self.folder / name).exists())
        self.assertFalse((self.folder / "02.begin.json").exists())

    def test_preflight_failure_or_interrupted_trial_cannot_be_retried(self):
        seal = timing.begin(self.folder, self.panel, {})
        guard = Mock(side_effect=[None, SystemExit("stop")])
        with self.assertRaisesRegex(SystemExit, "stop"):
            timing.collect(self.folder, self.panel, seal, {}, self.trial, guard)
        self.assertTrue((self.folder / "00.result.json").exists())
        self.assertFalse((self.folder / "01.begin.json").exists())
        with self.assertRaises(FileExistsError):
            timing.collect(self.folder, self.panel, seal, {}, self.trial, Mock())
        with self.assertRaises(FileNotFoundError):
            timing.verify(self.folder, self.panel, seal, "")

    def test_attempt_failure_retains_prior_work_and_stops(self):
        seal = timing.begin(self.folder, self.panel, {})
        trial = Mock(side_effect=RuntimeError("device"))
        with self.assertRaisesRegex(RuntimeError, "device"):
            timing.collect(self.folder, self.panel, seal, {}, trial, Mock())
        self.assertTrue((self.folder / "00.failure.json").exists())
        self.assertTrue((self.folder / "00.begin.json").exists())
        self.assertFalse((self.folder / "01.begin.json").exists())

    def test_resealed_row_and_changed_manifest_break_the_lineage(self):
        rows = self.rows()
        seal = timing.begin(self.folder, self.panel, {})
        trial = Mock(side_effect=[{k: v for k, v in row.items() if k != "trial"} for row in rows])
        final = timing.collect(self.folder, self.panel, seal, {}, trial, Mock())
        with self.assertRaisesRegex(ValueError, "schedule"):
            timing.verify(self.folder, self.panel, "wrong", final)
        path = self.folder / "07.result.json"
        item, _ = d27._read(path)
        item["row"]["cpu_s"] += 1
        path.unlink()
        d27._write(path, item)
        with self.assertRaisesRegex(ValueError, "receipt"):
            timing.verify(self.folder, self.panel, seal, final)
