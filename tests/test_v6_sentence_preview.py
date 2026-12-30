import hashlib
import io
import json
import unittest
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from threading import Event, Lock, get_ident
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from inkling_duplex.sentence_preview import MODES, STOPS, OnsetKokoro, OnsetSession, Revocation
from scripts import v6_sentence_preview as study
from scripts import v6_sentence_preview_native as native
from test_v6_first_sentence import Vocabulary


GOOD = (1, 2, 3, 4, STOPS[0])
CAP = (1, 2, 3, *range(1000, 1189))
REPEAT = (1, 2, 3, 4, 3, 4, 3, STOPS[0])
PROMPTS = {0: [31], 36: [32], 72: [33]}


def waveform(text):
    return np.array([0, 0, len(text) / 100, -0.5, 0], dtype=np.float32)


class Generator:
    def __init__(self, ids=GOOD, before=None):
        self.ids = ids
        self.before = before
        self.closed = 0
        self.requests = []
        self.edit = lambda e: e

    @contextmanager
    def stream(self, prompt, code, stops, cap):
        self.requests.append((tuple(prompt), code, tuple(stops), cap, get_ident()))
        try:
            yield self.events()
        finally:
            self.closed += 1

    def events(self):
        for i, token in enumerate(self.ids):
            if self.before:
                self.before(i)
            stop = token in STOPS
            reason = "stop" if stop else "length" if i == 191 else None
            yield self.edit(SimpleNamespace(index=i, token_id=token, is_stop=stop, finish_reason=reason))


class Voice(OnsetKokoro):
    def __init__(self, render=waveform):
        self.signal = render
        self._load_lock = Lock()
        self._run_lock = Lock()
        self._run = SimpleNamespace(terminate=False)
        self._model = SimpleNamespace(create=self.create)
        self.calibrate = False
        self.sentences = []
        self.workers = set()
        self.entered = Event()
        self.cancelled = Event()
        self.done = Event()
        self.rate = 24000

    def create(self, sentence, *, voice, speed, lang):
        self.sentences.append(sentence)
        self.workers.add(get_ident())
        self.entered.set()
        return self.signal(sentence), self.rate

    def cancel(self):
        with self._run_lock:
            self._run.terminate = True
            self._run = SimpleNamespace(terminate=False)
            self.cancelled.set()

    def render(self, work):
        try:
            super().render(work)
        finally:
            self.done.set()


class Watch(Revocation):
    def __init__(self, generator):
        super().__init__()
        self.generator = generator
        self.published = []

    def _release(self, work, chunk, queue):
        if not self.generator.closed:
            raise AssertionError("Release before completion")
        if super()._release(work, chunk, queue):
            self.published.append(chunk.copy())
            return True
        return False


def trial(ids=GOOD, *, mode="preview", generator=None, voice=None, turn=None):
    engine = generator if generator is not None else Generator(ids)
    with OnsetSession(engine, Vocabulary(), voice if voice is not None else Voice()) as session:
        return session.measure([23], 0, mode, turn=turn)


def sync(event):
    if not event.wait(3):
        raise AssertionError("Missed synchronization point")


class OnsetTests(unittest.TestCase):
    def test_unchanged_native_head_remainder_and_gaps(self):
        sentences = ["Time to go.", "Bring the map.", "Wait!"]
        gap = np.zeros(4320, np.float32)
        expected = np.concatenate((waveform(sentences[0]), gap, waveform(sentences[1]), gap, waveform(sentences[2])))
        for mode in MODES:
            engine, voice = Generator((1, 2, 3, 4, 5, STOPS[1])), Voice()
            turn = Watch(engine)
            r = trial(mode=mode, generator=engine, voice=voice, turn=turn)
            self.assertEqual(r["status"], "accepted")
            self.assertEqual(voice.sentences, sentences)
            self.assertEqual(len(turn.published), 1 if mode == "whole" else 3)
            self.assertEqual(np.concatenate(turn.published).tobytes(), expected.tobytes())
            self.assertEqual(r["audio"]["pcm"], hashlib.sha256(expected.tobytes()).hexdigest())
            self.assertEqual(r["audio"]["leading_zeros"], 2)
            self.assertGreaterEqual(r["audio"]["first_nonzero_ready_ns"], r["decision_ns"])
            self.assertEqual(
                r["audio"]["projected_first_nonzero_ns"] - r["audio"]["first_nonzero_ready_ns"],
                2 * 10**9 // 24000,
            )
            self.assertEqual(r["offer_after"], 3 if mode == "preview" else None)
            self.assertEqual(sum(w["creates"] for w in r["work"]), 3)
            self.assertNotIn("Time to go", json.dumps(r, allow_nan=False))

    def test_private_completion_during_real_iterator_call(self):
        resume = Event()
        voice = Voice()

        def render(text):
            sync(resume)
            return waveform(text)

        def before(index):
            if index == 3:
                sync(voice.entered)
                resume.set()
                sync(voice.done)
                self.assertEqual(turn.published, [])

        voice.signal = render
        engine = Generator(before=before)
        turn = Watch(engine)
        row = trial(generator=engine, voice=voice, turn=turn)
        preview, tail = row["work"]
        self.assertTrue(preview["preview"])
        self.assertLessEqual(preview["end_ns"], row["decision_ns"])
        self.assertGreater(preview["decoder_overlap_ns"], 0)
        self.assertEqual(tail["decoder_overlap_ns"], 0)
        self.assertEqual(voice.sentences, ["Time to go.", "Bring the map."])

    def test_late_repeat_stops_voice_but_finishes_the_decoder(self):
        voice = Voice()

        def hold(text):
            sync(voice.cancelled)
            return waveform(text)

        voice.signal = hold
        engine = Generator(REPEAT, before=lambda i: sync(voice.entered) if i == 3 else None)
        turn = Watch(engine)
        r = trial(generator=engine, voice=voice, turn=turn)
        self.assertEqual((r["generated"], r["terminal"], r["first_repeat_at"]), (8, "stop", 7))
        self.assertEqual((r["native_status"], r["status"]), ("candidate", "repeated_trigram"))
        self.assertTrue(voice.cancelled.is_set())
        self.assertEqual(voice.sentences, ["Time to go."])
        self.assertEqual(turn.published, [])
        self.assertFalse(r["work"][0]["released"])
        self.assertEqual(r["work"][0]["generated_frames"], 5)
        self.assertIsNone(r["audio"])

    def test_cap_rejection_and_markup_keep_even_completed_previews_private(self):
        for ids, status in (
            (CAP, "incomplete"), (REPEAT, "repeated_trigram"), ((1, 2, 3, 6, STOPS[0]), "blocked"),
            ((1, 2, 3, 7, STOPS[0]), "blocked"), ((1, 2, 3, 999), "blocked"),
            ((1, 2, 3, 248070), "blocked"), ((1, 2, 3, 99, STOPS[0]), "changed_head"),
            ((1, 2, 3, 98, STOPS[0]), "changed_head"),
        ):
            with self.subTest(status=status, last=ids[-1]):
                voice = Voice()
                engine = Generator(ids, before=lambda i: sync(voice.done) if i == 3 else None)
                turn = Watch(engine)
                row = trial(generator=engine, voice=voice, turn=turn)
                self.assertEqual(row["status"], status)
                self.assertEqual(turn.published, [])
                self.assertIsNone(row["audio"])
                self.assertEqual(len(row["work"]), 1)
                self.assertEqual(row["work"][0]["generated_frames"], 5)
                self.assertIsNotNone(row["work"][0]["discard_ns"])
                self.assertEqual(voice.sentences, ["Time to go."])

    def test_writing_the_last_legal_stop_is_not_truncation(self):
        for stop in STOPS:
            r = trial((*CAP[:-1], stop))
            self.assertEqual((r["generated"], r["status"], r["terminal"]), (192, "accepted", "stop"))

    def test_wait_controls_never_synthesize_rejections(self):
        for mode in ("whole", "split"):
            for ids in (CAP, REPEAT, (1, 2, 3, 6, STOPS[0]), (STOPS[0],)):
                r = trial(ids, mode=mode)
                self.assertEqual(r["work"], [])
                self.assertIsNone(r["audio"])

    def test_short_and_protected_boundaries_wait_without_a_preview(self):
        for ids in ((1, 2, STOPS[0]), (9, 10, 11, 12, 13, STOPS[0])):
            for mode in MODES:
                r = trial(ids, mode=mode)
                self.assertEqual(r["status"], "accepted")
                self.assertIsNone(r["offer_after"])
                self.assertEqual(len(r["work"]), 1)
                self.assertGreaterEqual(r["work"][0]["start_ns"], r["decision_ns"])

    def test_precancel_and_single_use(self):
        gen = Generator()
        token = Revocation()
        token.cancel()
        r = trial(generator=gen, turn=token)
        self.assertEqual(r["status"], "cancelled")
        self.assertEqual(gen.requests, [])
        with self.assertRaisesRegex(ValueError, "fresh"):
            trial(generator=gen, turn=token)

    def test_barge_in_then_same_request_has_no_cached_audio(self):
        voice = Voice()
        gen = Generator()
        turn = Watch(gen)

        def before(i):
            if i == 3:
                sync(voice.done)
                turn.cancel()

        gen.before = before
        with OnsetSession(gen, Vocabulary(), voice) as session:
            first = session.measure([23], 0, "preview", turn=turn)
            gen.before = None
            second = session.measure([23], 0, "preview")
        self.assertEqual((first["status"], second["status"]), ("cancelled", "accepted"))
        self.assertEqual(turn.published, [])
        self.assertEqual(voice.sentences, ["Time to go.", "Time to go.", "Bring the map."])
        self.assertEqual(len(voice.workers), 1)
        self.assertNotIn(get_ident(), voice.workers)

    def test_barge_in_during_tail_prevents_further_delivery(self):
        gen = Generator((1, 2, 3, 4, 5, STOPS[0]))
        turn = Watch(gen)

        def barge(text):
            if text == "Bring the map.":
                turn.cancel()
            return waveform(text)

        voice = Voice(barge)
        r = trial(generator=gen, voice=voice, turn=turn)
        self.assertEqual(r["status"], "cancelled")
        self.assertEqual(voice.sentences, ["Time to go.", "Bring the map."])
        self.assertEqual(len(turn.published), 1)
        self.assertEqual(len(r["audio"]["segments"]), 1)

    def test_cancel_at_commit_wins_over_completed_private_audio(self):
        class AtCommit(Watch):
            def _release(self, work, chunk, queue):
                self.cancel()
                return super()._release(work, chunk, queue)

        gen, voice = Generator(), Voice()
        turn = AtCommit(gen)
        row = trial(generator=gen, voice=voice, turn=turn)
        self.assertEqual(row["status"], "cancelled")
        self.assertEqual(voice.sentences, ["Time to go."])
        self.assertEqual(turn.published, [])
        self.assertIsNone(row["audio"])

    def test_source_exception_stops_and_drains_active_voice(self):
        voice = Voice()

        def hold(text):
            sync(voice.cancelled)
            return waveform(text)

        def before(i):
            if i == 3:
                sync(voice.entered)
                raise RuntimeError("stream failed")

        voice.signal = hold
        gen = Generator(before=before)
        with self.assertRaisesRegex(RuntimeError, "stream failed"):
            trial(generator=gen, voice=voice)
        self.assertEqual(gen.closed, 1)
        self.assertTrue(voice.done.is_set())
        self.assertTrue(voice.cancelled.is_set())

    def test_bad_events_and_no_terminal_are_hard_errors(self):
        for update in ({"index": 1}, {"token_id": -1}, {"is_stop": True}, {"finish_reason": "length"}):
            gen = Generator()
            gen.edit = lambda e: SimpleNamespace(**(vars(e) | update))
            with self.assertRaisesRegex(ValueError, "generation event"):
                trial(generator=gen)
        with self.assertRaisesRegex(RuntimeError, "terminal"):
            trial((1, 2, 3))

    def test_native_failure_or_bad_pcm_is_never_retried(self):
        def fail(_):
            raise RuntimeError("native failure")

        for signal in (fail, lambda _: np.zeros(2, np.float32), lambda _: np.array([np.nan], np.float32)):
            voice = Voice(signal)
            with self.assertRaises((ValueError, RuntimeError)):
                trial(voice=voice)
            self.assertEqual(voice.sentences, ["Time to go."])
        voice = Voice()
        voice.rate = 16000
        with self.assertRaisesRegex(RuntimeError, "Hz"):
            trial(voice=voice)


class ReceiptTests(unittest.TestCase):
    def panel(self, ids=GOOD):
        gen, voice, seen = Generator(ids), Voice(), []
        panel = study.collect(gen, Vocabulary(), voice, PROMPTS, guard=lambda: None, emit=seen.append)
        self.assertFalse(panel["timing_evidence"])
        self.assertEqual(seen, panel["rows"])
        self.assertEqual(len(gen.requests), gen.closed)
        self.assertEqual(gen.closed, 36)
        self.assertEqual(voice.sentences.count("Ready."), 1)
        self.assertEqual(len(voice.workers), 1)
        self.assertTrue(all(t[2:] == (STOPS, 192, get_ident()) for t in gen.requests))
        return panel

    def test_balanced_and_private_without_synthetic_speed(self):
        panel = self.panel()
        self.assertEqual(panel["audit"]["matched_accepted"], list(range(12)))
        self.assertEqual(panel["audit"]["proposed"], 12)
        self.assertEqual(panel["audit"]["failures"], [])
        self.assertEqual(sorted(Counter(study.ORDER).values()), [2] * 6)
        for code in range(4):
            self.assertEqual({order[0] for order in study.ORDER[code::4]}, {"A", "B", "C"})
        self.assertNotIn("paired", panel)
        self.assertNotIn("Bring the map", json.dumps(panel, allow_nan=False))

    def test_missing_release_corrupt_trace_or_prompt_drift_fails_closed(self):
        original = self.panel()["rows"]
        with self.assertRaises(ValueError):
            study.audit(original[:-1])
        for field, bad in (
            ("frames", 12), ("release_ns", [0]), ("first_nonzero_ready_ns", 0), ("leading_zeros", 4),
        ):
            rows = deepcopy(original)
            rows[0]["audio"][field] = bad
            with self.assertRaises(ValueError):
                study.audit(rows)
        original[0]["prompt"] = "different"
        with self.assertRaises(ValueError):
            study.audit(original)

    def test_record_path_and_sample_mismatch_as_negative(self):
        rows = self.panel()["rows"]
        rows[2]["tokens"] = "different"
        rows[3]["audio"]["pcm"] = "different"
        rows[8]["audio"]["segments"][0]["pcm"] = "different"
        result = study._report(rows)
        self.assertIsNone(result["paired"])
        self.assertEqual(result["failures"], [
            {"index": 0, "differences": ["tokens"]}, {"index": 1, "differences": ["pcm"]},
            {"index": 2, "differences": ["segments"]},
        ])

    def test_recompute_overlap_and_offer_clock(self):
        original = self.panel()["rows"]
        for field in ("decoder_overlap_ns", "issued_ns", "create_ns"):
            rows = deepcopy(original)
            work = rows[2]["work"][0]
            work[field] = 0 if field == "issued_ns" else work[field] + 1
            with self.assertRaises(ValueError):
                study.audit(rows)

    def test_all_rejected_denominator_and_waste(self):
        rows = self.panel(REPEAT)["rows"]
        result = study._report(rows)
        self.assertEqual(result["matched_accepted"], [])
        self.assertIsNone(result["paired"])
        self.assertEqual(result["discarded"], {"repeated_trigram": 12})
        self.assertEqual(result["cost_all_attempts"]["preview"]["n"], 12)
        self.assertEqual(result["cost_all_attempts"]["split"]["synthesize_calls"], 0)

    def test_first_guard_stops_before_warmup(self):
        voice = Voice()
        with self.assertRaisesRegex(RuntimeError, "refused"):
            study.collect(Generator(), Vocabulary(), voice, PROMPTS, guard=lambda: False, emit=lambda _: None)
        self.assertEqual(voice.sentences, [])

    def test_first_synthesis_failure_is_retained_and_stops_the_panel(self):
        def fail(text):
            if text == "Ready.":
                return waveform(text)
            raise RuntimeError("private")

        saved = []
        engine = Generator()
        with self.assertRaisesRegex(RuntimeError, "private"):
            study.collect(engine, Vocabulary(), Voice(fail), PROMPTS, guard=lambda: None, emit=saved.append)
        self.assertEqual(engine.closed, 1)
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0]["error"], "RuntimeError")
        self.assertNotIn("private", json.dumps(saved))
        self.assertGreaterEqual(saved[0]["wall_ns"], 0)

    def test_pinned_prompt_extraction_never_loads_targets(self):
        x = np.full((73, 224), -1, np.int64)
        for i, ids in PROMPTS.items():
            x[i, 0] = ids[0]
        for invalid in (False, True):
            if invalid:
                x[36, 2] = 3
            out = io.BytesIO()
            np.savez(out, prompts=x, targets=np.array(["unreadable"], dtype=object))
            raw = out.getvalue()
            with self.assertRaisesRegex(ValueError, "original P40"):
                native._prompts(raw)
            with patch.object(native, "DEV", hashlib.sha256(raw).hexdigest()):
                if invalid:
                    with self.assertRaisesRegex(ValueError, "padding"):
                        native._prompts(raw)
                else:
                    self.assertEqual(native._prompts(raw), PROMPTS)
