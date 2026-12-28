from __future__ import annotations

import unittest
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from threading import Event, get_native_id
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np

from inkling_duplex.engine import synthesize_with_style
from inkling_duplex.speech import PhraseSynthesis, _speech_current

TRACE = ContextVar("synthesis_test_trace", default=None)


class Recorder:
    def __init__(self):
        self.calls = []
        self.voice = "af_heart"
        self.tts = SimpleNamespace(engine_speed=lambda speed, name: speed)
        self.cancels = []
        self._ready = False
        self.render = lambda text: None
        self.release = Event()

    def warm(self):
        if not self._ready:
            self.synthesize("Ready.")

    def synthesize(self, text, style=None):
        self.entered_ns = perf_counter_ns()
        self.call_thread = get_native_id()
        self.last_style = style
        self.calls.append((text, self.call_thread, style, TRACE.get()))
        self.render(text)
        self._ready = True
        return np.ones(32, np.float32)

    def cancel(self):
        self.cancels.append(get_native_id())
        self.release.set()


def scheduled(pool, voice, current, spoken, style):
    return PhraseSynthesis(
        pool, lambda text: synthesize_with_style(voice, text, style),
        lambda text, audio: spoken.append((text, len(audio))), current.is_set, voice.cancel,
    )


class ControlTests(unittest.TestCase):
    def test_main_warm_and_live_phrase_have_different_callers(self):
        raw = Recorder()
        raw.warm()
        current = Event()
        current.set()
        spoken = []
        with ThreadPoolExecutor(1) as pool:
            speech = scheduled(pool, raw, current, spoken, None)
            speech.submit("The train arrives soon.")
            speech.finish()
        self.assertEqual(spoken, [("The train arrives soon.", 32)])
        self.assertNotEqual(raw.calls[0][1], raw.calls[1][1])


class PreparedTests(unittest.TestCase):
    def setUp(self):
        from inkling_duplex.synthesis_prepared import prepared_voice

        self.prepare = prepared_voice
        self.raw = Recorder()
        self.valid = Event()
        self.valid.set()
        self.entered = Event()
        self.style = SimpleNamespace(speed=0.94)
        self.spoken = []

    def wait_on_first(self, text):
        if text == "Stop.":
            self.entered.set()
            if not self.raw.release.wait(2):
                raise TimeoutError("Cancellation was blocked by synthesis")

    def test_real_scheduler_with_one_owned_thread_and_exact_style(self):
        with self.prepare(self.raw) as voice, ThreadPoolExecutor(1) as pool:
            voice.warm()
            scheduler_id = pool.submit(get_native_id).result()
            for style in (self.style, None):
                speech = scheduled(pool, voice, self.valid, self.spoken, style)
                self.assertTrue(speech.submit("The train arrives soon."))
                speech.finish()
        calls = self.raw.calls
        self.assertEqual([c[0] for c in calls], ["Ready.", "The train arrives soon.", "The train arrives soon."])
        self.assertEqual(len({c[1] for c in calls}), 1)
        self.assertNotIn(calls[0][1], (get_native_id(), scheduler_id))
        self.assertIs(calls[1][2], self.style)
        self.assertIsNone(calls[2][2])
        self.assertEqual(self.spoken, [("The train arrives soon.", 32)] * 2)

    def test_cancel_bypasses_busy_worker_suppresses_even_uncancellable_audio_and_recovers(self):
        self.raw.render = self.wait_on_first
        with self.prepare(self.raw) as voice, ThreadPoolExecutor(1) as pool:
            running = pool.submit(voice.synthesize, "Stop.")
            self.assertTrue(self.entered.wait(1))
            voice.cancel()
            self.assertEqual(self.raw.cancels, [get_native_id()])
            self.assertEqual(running.result(1).size, 0)
            self.assertEqual(len(voice.synthesize("Resume.")), 32)

    def test_preview_replaced_while_rendering(self):
        self.raw.render = self.wait_on_first
        with self.prepare(self.raw) as voice, ThreadPoolExecutor(1) as pool:
            speech = scheduled(pool, voice, self.valid, self.spoken, self.style)
            speech.preview("Stop.")
            self.assertTrue(self.entered.wait(1))
            self.assertTrue(speech.submit("Replacement."))
            speech.finish()
            self.assertEqual(self.spoken, [("Replacement.", 32)])
            self.assertEqual(len(self.raw.cancels), 1)

    def test_matching_preview_uses_only_one_render(self):
        with self.prepare(self.raw) as voice, ThreadPoolExecutor(1) as pool:
            speech = scheduled(pool, voice, self.valid, self.spoken, self.style)
            speech.preview("On time.")
            speech.submit("On time.")
            speech.finish()
            self.assertEqual(self.spoken, [("On time.", 32)])
            self.assertEqual(len(self.raw.calls), 2)
            self.assertFalse(self.raw.cancels)

    def test_context_predicate_checked_on_worker_before_and_after_render(self):
        with self.prepare(self.raw) as voice:
            token = _speech_current.set(self.valid.is_set)
            trace = TRACE.set("caller")
            try:
                self.raw.render = lambda text: self.valid.clear()
                self.assertEqual(voice.synthesize("Revised.").size, 0)
                self.assertEqual(voice.synthesize("Suppressed.").size, 0)
            finally:
                TRACE.reset(trace)
                _speech_current.reset(token)
            self.assertEqual(len(voice.synthesize("Fresh.")), 32)
        self.assertEqual([c[0] for c in self.raw.calls], ["Ready.", "Revised.", "Fresh."])
        self.assertEqual([c[3] for c in self.raw.calls], [None, "caller", None])

    def test_queued_revision_and_audio_are_suppressed(self):
        self.raw.render = self.wait_on_first
        with self.prepare(self.raw) as voice, ThreadPoolExecutor(1) as pool:
            speech = scheduled(pool, voice, self.valid, self.spoken, None)
            speech.submit("Stop.")
            self.assertTrue(self.entered.wait(1))
            speech.submit("Old revision.")
            self.valid.clear()
            voice.cancel()
            speech.finish()
        self.assertEqual(self.spoken, [])
        self.assertEqual([c[0] for c in self.raw.calls], ["Ready.", "Stop."])

    def test_previously_warmed_voice_rejected(self):
        self.raw.warm()
        with self.assertRaises(ValueError), self.prepare(self.raw):
            self.fail("An already warmed main thread cannot be moved")

    def test_failures_surface_and_worker_recovers(self):
        def failing(text):
            raise ValueError(text)

        with self.prepare(self.raw) as voice:
            self.raw.render = failing
            with self.assertRaisesRegex(ValueError, "Bad"):
                voice.synthesize("Bad.")
            self.raw.render = lambda text: None
            self.assertEqual(len(voice.synthesize("Ok.")), 32)

    def test_close_cancels_running_call_and_rejects_reuse(self):
        self.raw.render = self.wait_on_first
        with ThreadPoolExecutor(1) as pool:
            with self.prepare(self.raw) as voice:
                pending = pool.submit(voice.synthesize, "Stop.")
                self.assertTrue(self.entered.wait(1))
            self.assertEqual(pending.result(1).size, 0)
            with self.assertRaises(RuntimeError):
                voice.synthesize("Closed.")
            with self.assertRaises(RuntimeError):
                voice.warm()
            voice.cancel()
            self.assertEqual(len(self.raw.cancels), 1)

    def test_recursive_calls_rejected_without_waiting_on_same_thread(self):
        with self.prepare(self.raw) as voice:
            self.raw.render = lambda text: voice.synthesize("Nested.")
            with self.assertRaisesRegex(RuntimeError, "Recursive"):
                voice.synthesize("Outer.")


class ScheduleTests(unittest.TestCase):
    def test_balanced_crossovers_and_all_worker_rows(self):
        from scripts.synthesis_first_audio_v8.score import validate_order
        from scripts.synthesis_first_audio_v8.study import schedule, starts

        jobs = schedule()
        workers = list(starts())
        self.assertEqual((len(jobs), len(workers)), (186, 62))
        self.assertEqual([w["arm"] for w in workers[:8]], list("LIILILLI"))
        for arm in ("L", "I"):
            for pos in range(3):
                ids = sorted(j["case"] for j in jobs if j["position"] == pos and j["arm"] == arm)
                self.assertEqual(ids, list(range(31)))
        for pair in range(31):
            ids = [j["case"] for j in jobs if j["pair"] == pair]
            self.assertEqual(ids[:3], ids[3:])
            self.assertEqual(len(set(ids)), 3)
        validate_order(jobs, workers)
        with self.assertRaises(ValueError):
            validate_order(jobs[1:], workers)
        with self.assertRaises(ValueError):
            validate_order(jobs, workers[::-1])

    def test_nonmonotone_piece_clocks_and_missing_eos_rejected(self):
        from scripts.synthesis_first_audio_v8.traces import Trace

        for times, eos in (([0.2], 0.3), ([0.2, 0.1], 0.3), ([0.2, 0.3], 0.25), ([0.2, 0.3], float("nan"))):
            case = dict(token_times=times, pieces=["On", " time."], first_token_s=0.2, total_s=eos)
            with self.assertRaises(ValueError):
                Trace(case, ("On time.",), (eos,), 0)

    def test_partial_blocks_charge_only_pre_completion_starvation(self):
        from scripts.synthesis_first_audio_v8.stream import starvation

        result = starvation([(602, 166), (602, 768), (1150, 220), (1150, 768)], 1150)
        self.assertEqual(result, {"gap_samples": 934, "gap_ticks": 2})

    def test_no_cold_or_steady_regression_can_be_hidden_by_the_first_reply(self):
        from scripts.synthesis_first_audio_v8.score import LATENCY, criteria

        arms = {"trial": dict(missed=0, gap_samples=0), "reference": dict(missed=4, gap_samples=0)}
        first = dict(metrics={LATENCY: dict(mean_delta_ms=-100, p95_ratio=0.8), "cold_ms": dict(ratio=1.01)},
                     paired_delta_ms={LATENCY: [-122, -78]}, totals=arms, added_gap_turns=0)
        steady = dict(metrics={LATENCY: dict(ratio=1, p95_ratio=1), "render_ms": dict(ratio=1),
                               "cpu_ms": dict(ratio=1.001)}, totals=arms, added_gap_turns=1)
        failed = {k for k, ok in criteria(first, steady).items() if not ok}
        self.assertEqual(failed, {"total_cold", "steady_cpu", "gap_turns"})

    def test_paired_bootstrap_keeps_all_observations_from_a_start(self):
        from scripts.synthesis_first_audio_v8.score import intervals

        pairs = [(dict(pair=pair, ms=ms), dict(pair=pair, ms=20)) for pair in range(3) for ms in (15, 21)]
        self.assertEqual(intervals(pairs, ["ms"], {i: i for i in range(3)})["ms"], [-2, -2])

    def test_real_phrase_stream_moves_combined_pcm_through_the_injected_voice(self):
        from scripts.synthesis_first_audio_v8.render import prepare
        from scripts.synthesis_first_audio_v8.score import signal
        from scripts.synthesis_first_audio_v8.stream import StreamingLoop
        from scripts.synthesis_first_audio_v8.traces import Trace

        case = dict(id="public", group="train", pieces=["Got it.", " The", " train."], token_times=[0.001, 0.002, 0.003],
                    total_s=0.004, first_token_s=0.001, speed=0.94)
        trace = Trace(case, ("Got it.", "The train."), (0.002, 0.004), 1)
        outputs = []
        for arm in ("L", "I"):
            raw = Recorder()
            with prepare(raw, arm) as (voice, pool, _, _), StreamingLoop(voice, pool, raw) as loop:
                row = loop.run(dict(position=0, phase_ms=8), trace)
                outputs.append(signal(row))
                self.assertEqual(row["samples"], 64)
                self.assertGreaterEqual(row["first_content_ms"], row["first_nonquiet_ms"])
                self.assertEqual([entry["source_s"] for entry in row["phrases"]], [0.002, 0.004])
                self.assertEqual([item[0] for item in raw.calls], ["Ready.", "Got it.", "The train."])
                self.assertEqual([item[2].speed for item in raw.calls[1:]], [0.94, 0.94])
                self.assertEqual(raw.calls[0][1] == raw.calls[1][1], arm == "I")
                self.assertEqual(raw.calls[1][1], raw.calls[-1][1])
        self.assertEqual(outputs[0], outputs[1])

    def test_profile_counts_nested_calls_without_changing_the_return_value(self):
        from scripts.synthesis_first_audio_v8.probes import profile

        def library():
            return 4

        def tokenizer():
            return library() + library()

        codes = {library.__code__: "library", tokenizer.__code__: "tokenizer"}
        with ThreadPoolExecutor(1) as pool:
            value, evidence = pool.submit(profile, codes, tokenizer).result()
        self.assertEqual(value, 8)
        self.assertEqual(evidence["calls"], {"library": 2, "tokenizer": 1})
        self.assertGreaterEqual(evidence["inclusive_ms"]["tokenizer"], evidence["inclusive_ms"]["library"])
