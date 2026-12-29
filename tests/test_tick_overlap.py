import sys
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import nullcontext
from threading import Event, current_thread
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

import scripts
from inkling_duplex.endpoint_audio import EndpointAudio
from inkling_duplex.speech import RecognizedSpeech
from inkling_duplex.streaming_asr import StreamingAdapter
from inkling_duplex.tick_overlap import TickOverlap
from inkling_duplex.tone_reply import ToneReplies
from inkling_duplex.turn_encoder import TICK, TurnEncoder
from scripts import v6_tick_overlap as wiring
from scripts.v6_tone_listen import Turn
from tests.test_tone_reply import FakeDecoder, Vocabulary
from tests.test_v6_tone_listen import Trace, pcm


def current():
    return True


def signal(event):
    if not event.wait(3):
        raise AssertionError("Missing synchronization signal")


class Acoustic(Turn):
    def __init__(self, reader):
        self.trace = Trace()
        super().__init__(self.trace)
        self.reader = reader
        self.finishers = []

    def finish(self, tail):
        self.finishers.append((current_thread(), tail.copy()))
        self.reader.on_tick()
        return super().finish(tail)


class Reader:
    def __init__(self):
        self.turns = []
        self.on_tick = Mock()

    def stream(self):
        self.turns.append(Acoustic(self))
        return self.turns[-1]


class ASR:
    def __init__(self):
        self.speech = RecognizedSpeech("Ready", (("Ready", 0.0, 0.02),))
        self.status = "ok"
        self.flush = Mock(return_value="Ready")
        self.align = Mock()
        self.cancel = Mock()
        self.close = Mock()

    def begin(self):
        self.blocks = []
        return SimpleNamespace(
            push=lambda block: self.blocks.append(block.copy()),
            finish_text=self.flush, finish=self.finish, cancel=self.cancel,
        )

    def finish(self):
        self.align()
        return SimpleNamespace(status=self.status, speech=self.speech)


class TickOverlapTests(TestCase):
    def setUp(self):
        self.worker = self.enterContext(ThreadPoolExecutor(max_workers=1))
        self.owner = self.worker.submit(current_thread).result(timeout=3)
        self.reader = Reader()
        self.decoder = FakeDecoder()
        self.base = ToneReplies(
            self.worker, TurnEncoder(self.reader), self.decoder, Mock(return_value=[81, 93]),
            Vocabulary(), (248046, 248044), "system", audit=True,
        )
        self.agent = self.enterContext(TickOverlap(self.base))
        self.asr = ASR()
        self.adapter = self.agent.source.checked(
            StreamingAdapter(self.agent.source.attach(self.asr), timeout_s=4)
        )
        self.addCleanup(self.adapter.close)
        self.pcm = pcm(2 * TICK + 448)

    def start(self, samples, adapter=None):
        item = (adapter or self.adapter).begin(73)
        for offset in range(0, len(samples), 512):
            self.assertTrue(item.push(73 + offset, samples[offset : offset + 512]))
        return item

    def recognize(self, samples, adapter=None, *, expected="ok"):
        item = self.start(samples, adapter)
        try:
            speech = item.stop(73 + len(samples), samples)
            self.assertEqual(item.metrics()["status"], expected)
            return speech
        finally:
            item.cancel()

    def answer(self, samples=None, text="Ready", *, agent=None, valid=current):
        turn = EndpointAudio.capture(self.pcm if samples is None else samples, text, [])
        return (agent or self.agent)(turn, valid)

    def drain(self):
        self.worker.submit(current).result(timeout=3)

    @property
    def metrics(self):
        return self.agent.measurements[-1]["tick_overlap"]

    def test_overlap_precedes_asr_flush_completion_on_original_tone_worker(self):
        entered = Event()
        self.reader.on_tick.side_effect = entered.set
        self.asr.flush.side_effect = lambda: (signal(entered), "Ready")[1]
        self.assertEqual(self.recognize(self.pcm), self.asr.speech)
        self.asr.cancel.assert_called_once()
        self.assertEqual(self.decoder.requests, [])
        self.assertEqual(self.answer(), "I can help with that. Let us begin.")
        self.assertEqual(self.metrics["status"], "hit")
        self.assertEqual(self.metrics["tail_samples"], 448)
        self.assertGreaterEqual(self.metrics["queue_s"], 0)
        self.assertGreater(self.metrics["asr_overlap_s"], 0)
        self.assertAlmostEqual(
            self.metrics["asr_overlap_s"] + self.metrics["after_asr_s"], self.metrics["finish_s"]
        )
        self.assertEqual(self.agent.source.counts, {"submitted": 1, "hits": 1})
        self.assertEqual(self.adapter.counts, {"ok": 1})
        self.assertEqual(len(self.reader.turns), 1)
        [(owner, tail)] = self.reader.turns[0].finishers
        self.assertIs(owner, self.owner)
        np.testing.assert_array_equal(tail, self.pcm[-448:])
        np.testing.assert_array_equal(np.concatenate(self.asr.blocks), self.pcm)

    def test_bitwise_parity_across_vad_phases_and_both_routes(self):
        reference = StreamingAdapter(self.base.source.attach(ASR()))
        self.addCleanup(reference.close)
        for control in ("audio", "mix"):
            self.base.control = self.agent.control = control
            for n in (0, 1, 192, 448, 704, 960, 1216, 1279):
                with self.subTest(control=control, residual=n):
                    wave = pcm(4 * TICK + n)
                    speech = self.recognize(wave, reference)
                    answer = self.answer(wave, agent=self.base)
                    expected = self.decoder.requests[-1]
                    before = self.base.measurements[-1]
                    self.assertEqual(self.recognize(wave), speech)
                    self.assertEqual(self.answer(wave), answer)
                    self.assertEqual(self.metrics["status"], "hit" if n else "no_residual")
                    actual = self.decoder.requests[-1]
                    self.assertEqual((expected[0], expected[2:]), (actual[0], actual[2:]))
                    self.assertEqual(np.asarray(expected[1]).tobytes(), np.asarray(actual[1]).tobytes())
                    for key in (
                        "speech_sha256", "code", "tick_source", "prompt_sha256", "token_sha256",
                        "status", "limited", "incomplete", "generated_count", "phrases",
                    ):
                        self.assertEqual(before[key], self.agent.measurements[-1][key])
                    a, b = self.reader.turns[-2:]
                    self.assertEqual(len(a.finishers), 1)
                    self.assertEqual(len(b.finishers), 1)
                    self.assertEqual(
                        np.concatenate(a.trace.blocks).tobytes(), np.concatenate(b.trace.blocks).tobytes()
                    )
        self.assertEqual(self.agent.source.counts["submitted"], 14)

    def test_prepared_score_is_single_use(self):
        self.recognize(self.pcm)
        self.assertEqual(self.answer(), self.answer())
        self.assertEqual(self.metrics["status"], "replay")
        self.assertEqual(self.agent.source.counts["hits"], 1)
        self.assertEqual(len(self.reader.turns), 2)

    def test_any_pcm_or_transcript_mismatch_consumes_the_slot(self):
        for index in (0, -1, None):
            with self.subTest(index=index):
                self.recognize(self.pcm)
                wave = self.pcm.copy()
                if index is not None:
                    wave[index] = np.nextafter(wave[index], np.float32(1))
                self.answer(wave, "Changed" if index is None else "Ready")
                self.assertEqual(self.metrics["status"], "replay")
                self.answer()
                self.assertEqual(self.metrics["status"], "replay")
        self.assertNotIn("hits", self.agent.source.counts)

    def test_no_speculation_on_incomplete_tick_or_aligned_input(self):
        self.recognize(self.pcm[:900])
        self.assertIsNone(self.answer(self.pcm[:900]))
        self.assertEqual(self.agent.measurements[-1]["status"], "invalid_input")
        self.recognize(self.pcm[:TICK])
        self.reader.on_tick.assert_not_called()
        self.assertIsNotNone(self.answer(self.pcm[:TICK]))
        self.assertEqual(self.metrics["status"], "no_residual")
        self.assertNotIn("submitted", self.agent.source.counts)

    def test_asr_declines_and_malformed_words_never_authorize_cached_scores(self):
        for status, words, expected in (
            ("no_path", (), "no_path"),
            ("ok", (), "invalid"),
            ("ok", (("Different", 0, 0.02),), "invalid"),
            ("ok", (("Ready", 0, 90),), "invalid"),
        ):
            with self.subTest(status=status, words=words):
                self.asr.status = status
                self.asr.speech = RecognizedSpeech("Ready", words)
                self.assertIsNone(self.recognize(self.pcm, expected=expected))
                self.answer()
                self.assertEqual(self.metrics["status"], "replay")
        self.assertNotIn("hits", self.agent.source.counts)

    def test_timeout_after_successful_backend_finish_forces_independent_replay(self):
        with patch("inkling_duplex.streaming_asr.monotonic", return_value=100.0) as clock:
            self.asr.align.side_effect = lambda: setattr(clock, "return_value", 110.0)
            self.assertIsNone(self.recognize(self.pcm, expected="timeout"))
        self.assertIsNotNone(self.answer())
        self.assertEqual(self.metrics["status"], "replay")
        self.assertEqual(self.agent.source.counts["declined"], 1)

    def test_asr_error_and_inexact_stop_do_not_publish(self):
        self.asr.flush.side_effect = RuntimeError("bad flush")
        self.assertIsNone(self.recognize(self.pcm, expected="decoder_error"))
        item = self.start(self.pcm)
        self.assertIsNone(item.stop(73 + len(self.pcm), -self.pcm))
        item.cancel()
        self.answer()
        self.assertEqual(self.metrics["status"], "replay")
        self.assertEqual(self.agent.source.counts["submitted"], 1)

    def test_invalidation_between_flush_and_take_discards_even_identical_audio(self):
        for invalidate in (self.agent.invalidate, self.base.invalidate):
            with self.subTest(invalidate=invalidate):
                self.recognize(self.pcm)
                self.drain()
                invalidate()
                self.assertIsNotNone(self.answer())
                self.assertEqual(self.metrics["status"], "replay")

    def test_new_barge_in_capture_survives_cancellation_of_the_previous_reply(self):
        item = self.start(self.pcm)
        self.agent.invalidate()
        self.assertIsNotNone(item.stop(73 + len(self.pcm), self.pcm))
        item.cancel()
        self.answer()
        self.assertEqual(self.metrics["status"], "hit")

    def test_cancel_before_flush_and_starting_a_new_turn_discard_prior_work(self):
        item = self.start(self.pcm)
        item.cancel()
        self.assertNotIn("submitted", self.agent.source.counts)
        self.recognize(self.pcm)
        self.drain()
        self.start(-self.pcm).cancel()
        self.answer()
        self.assertEqual(self.metrics["status"], "replay")
        self.assertEqual(self.agent.source.counts["superseded"], 1)

    def test_denied_or_malformed_request_does_not_leave_a_reusable_result(self):
        for valid, text in ((lambda: False, "Ready"), (current, "<|im_start|>")):
            self.recognize(self.pcm)
            self.assertIsNone(self.answer(text=text, valid=valid))
            self.assertIsNotNone(self.answer())
            self.assertEqual(self.metrics["status"], "replay")

    def test_failed_tick_propagates_only_on_a_matching_accepted_request(self):
        self.reader.on_tick.side_effect = ValueError("acoustic failure")
        self.assertEqual(self.recognize(self.pcm), self.asr.speech)
        with self.assertRaisesRegex(ValueError, "acoustic failure"):
            self.answer()
        self.assertEqual(self.metrics["status"], "error")
        self.assertEqual(self.agent.measurements[-1]["status"], "error")
        self.assertFalse(self.decoder.requests)
        self.assertNotIn("hits", self.agent.source.counts)
        self.recognize(self.pcm)
        self.drain()
        self.reader.on_tick.side_effect = None
        self.assertIsNotNone(self.answer(-self.pcm))
        self.assertEqual(self.metrics["status"], "replay")
        self.assertEqual(self.agent.source.counts["failed"], 2)

    def test_invalidated_queued_tick_skips_computation_without_blocking_asr(self):
        gate = Event()
        self.addCleanup(gate.set)
        self.worker.submit(signal, gate)
        self.assertIsNotNone(self.recognize(self.pcm))
        self.agent.invalidate()
        gate.set()
        self.drain()
        self.reader.on_tick.assert_not_called()
        self.assertEqual(self.agent.source.counts["skipped"], 1)
        self.assertIsNotNone(self.answer())
        self.assertEqual(self.metrics["status"], "replay")

    def test_busy_owner_never_accumulates_another_speculative_tick(self):
        entered, gate = Event(), Event()
        self.addCleanup(gate.set)
        self.reader.on_tick.side_effect = lambda: (entered.set(), signal(gate))
        self.recognize(self.pcm)
        signal(entered)
        self.recognize(-self.pcm)
        self.assertEqual(self.agent.source.counts["submitted"], 1)
        self.assertEqual(self.agent.source.counts["busy"], 1)
        gate.set()
        self.assertIsNotNone(self.answer(-self.pcm))
        self.assertEqual(self.metrics["status"], "busy")
        self.assertEqual(self.agent.source.counts["discarded"], 1)
        self.assertEqual(len(self.reader.turns), 2)

    def test_invalidation_during_tick_never_publishes_an_answer_or_phrase(self):
        entered, gate, scheduling = Event(), Event(), Event()
        self.addCleanup(gate.set)
        self.reader.on_tick.side_effect = lambda: (entered.set(), signal(gate))
        self.recognize(self.pcm)
        signal(entered)
        publish = Mock()
        turn = EndpointAudio.capture(self.pcm, "Ready", [])
        with ThreadPoolExecutor(max_workers=1) as caller:
            result = caller.submit(
                self.agent.deliver_phrases, turn, lambda: scheduling.set() or True, publish
            )
            try:
                signal(scheduling)
                self.agent.invalidate()
            finally:
                gate.set()
            self.assertIsNone(result.result(timeout=3))
        self.assertFalse(self.decoder.requests)
        publish.assert_not_called()
        self.assertEqual(self.agent.source.counts["discarded"], 1)

    def test_cancelling_during_flush_cannot_publish_after_slow_cleanup(self):
        entered, resume, finishing, release = Event(), Event(), Event(), Event()
        self.addCleanup(release.set)
        self.addCleanup(resume.set)
        self.reader.on_tick.side_effect = lambda: (finishing.set(), signal(release))
        self.asr.flush.side_effect = lambda: (entered.set(), signal(resume), "Ready")[-1]
        item = self.start(self.pcm)
        with ThreadPoolExecutor(max_workers=1) as caller:
            response = caller.submit(item.stop, 73 + len(self.pcm), self.pcm)
            try:
                signal(entered)
                signal(finishing)
                item.cancel()
                self.assertIsNone(response.result(timeout=3))
            finally:
                release.set()
                resume.set()
        self.drain()
        self.assertEqual(item.metrics()["status"], "cancelled")
        self.assertEqual(self.agent.source.counts["discarded"], 1)
        self.assertEqual(self.agent.source.counts["declined"], 1)
        self.assertFalse(self.decoder.requests)
        self.assertIsNotNone(self.answer())
        self.assertEqual(self.metrics["status"], "replay")

    def test_close_joins_running_tick_before_giving_back_the_owner(self):
        entered, resume, closing = Event(), Event(), Event()
        self.addCleanup(resume.set)
        self.reader.on_tick.side_effect = lambda: (entered.set(), signal(resume))
        self.recognize(self.pcm)
        signal(entered)

        def observe_join(futures):
            closing.set()
            return wait(futures, timeout=3)

        with ThreadPoolExecutor(max_workers=1) as caller:
            with patch("inkling_duplex.tick_overlap.wait", side_effect=observe_join) as join:
                try:
                    closed = caller.submit(self.agent.close)
                    signal(closing)
                    self.assertFalse(closed.done())
                finally:
                    resume.set()
                closed.result(timeout=3)
                join.assert_called_once()
        self.assertIsNone(self.agent.generator)
        self.assertEqual(self.agent.source.counts["discarded"], 1)

    def test_recursive_request_cannot_wait_on_its_own_worker(self):
        checked = Event()

        def nested():
            with patch.object(self.worker, "submit", side_effect=AssertionError("Recursive submit")):
                with self.assertRaisesRegex(RuntimeError, "own worker"):
                    self.answer()
            checked.set()

        self.reader.on_tick.side_effect = nested
        self.recognize(self.pcm)
        signal(checked)
        self.assertIsNotNone(self.answer())
        self.assertEqual(len(self.decoder.requests), 1)

    def test_late_reply_cannot_consume_an_identical_newer_capture(self):
        self.recognize(self.pcm)
        entered, gate = Event(), Event()
        self.base.render.side_effect = lambda **kwargs: (entered.set(), signal(gate), [81, 93])[-1]
        with ThreadPoolExecutor(max_workers=1) as caller:
            result = caller.submit(self.answer)
            try:
                signal(entered)
                self.recognize(self.pcm)
            finally:
                gate.set()
            self.assertIsNotNone(result.result(timeout=3))
        self.assertEqual(self.metrics["status"], "replay")
        self.assertIsNotNone(self.answer())
        self.assertEqual(self.metrics["status"], "busy")
        self.assertEqual(self.agent.measurements[-1]["tick_source"], "stream")

    def test_close_releases_pending_work_and_never_closes_the_borrowed_worker(self):
        gate = Event()
        self.addCleanup(gate.set)
        self.worker.submit(signal, gate)
        self.recognize(self.pcm)
        self.agent.close()
        gate.set()
        self.drain()
        self.reader.on_tick.assert_not_called()
        self.assertIsNone(self.answer())
        with self.assertRaisesRegex(RuntimeError, "Closed listener"):
            self.adapter.begin(0)
        with self.assertRaisesRegex(RuntimeError, "Closed listener"):
            self.agent.source.attach(ASR())
        self.assertIsNotNone(self.answer(agent=self.base))

    def test_reject_non_acoustic_agents_and_replay_mode(self):
        self.base.control = "neutral"
        with self.assertRaises(ValueError):
            TickOverlap(self.base)
        args = SimpleNamespace(mode="call", asr="stream", replay=True)
        with self.assertRaises(ValueError):
            wiring.run_dialogue(args, {}, self.agent, None, self.agent.source)

    def test_microphone_rejects_recording_before_opening_any_device(self):
        args = SimpleNamespace(
            mode="call", asr="stream", replay=False, control="audio", mic=True, audit=True, out=None
        )
        with self.assertRaisesRegex(ValueError, "unrecorded"):
            wiring.run_dialogue(args, {}, self.base, None, self.base.source)

    def test_recorded_call_wiring_preserves_streaming_and_existing_live_controls(self):
        args = SimpleNamespace(
            mode="call", asr="stream", replay=False, control="audio", mic=False,
            audit=True, file="synthetic", out="unused", fallback="bounded",
        )
        record = {"profiles": {"batch": {"end_silence_s": 0.3}}}
        voice = Mock()
        decoder = ASR()
        live = SimpleNamespace(
            FileSource=Mock(return_value=object()), Settings=SimpleNamespace,
            LiveComponents=lambda *parts, **kwargs: SimpleNamespace(**kwargs),
            SileroStream=object, StaticTurnEnd=object, KokoroOnnxVoice=object,
        )
        call = SimpleNamespace(
            calls=SimpleNamespace(open_source=Mock(return_value=nullcontext())),
            streams=Mock(return_value="config"),
            alignment=lambda api, config, shared: {
                "streaming_asr": StreamingAdapter(shared.attach(decoder))
            },
        )

        def converse(source, settings, url, output, parts, *, streaming_asr):
            try:
                self.assertIs(source, live.FileSource.return_value)
                self.assertFalse(settings.speculate)
                self.assertEqual(settings.end_silence_s, 0.3)
                self.assertIsInstance(parts.audio_reply, TickOverlap)
                self.assertEqual(self.recognize(self.pcm, streaming_asr), decoder.speech)
                self.assertIsNotNone(self.answer(agent=parts.audio_reply))
                return {"latency": [1]}
            finally:
                streaming_asr.close()

        live.converse = converse
        modules = {
            "inkling_duplex.live": SimpleNamespace(MicSource=Mock(), wake_on_audio=object()),
            "scripts.v6_dialogue_call": SimpleNamespace(dialogue_voice=Mock(return_value=voice)),
            "scripts.v6_dialogue_asr": SimpleNamespace(warmed=Mock(return_value=nullcontext(object()))),
        }
        with patch.dict(sys.modules, modules), patch.multiple(
            scripts, create=True, v6_audio_call=call, v6_live=live
        ):
            result = wiring.run_dialogue(args, record, self.base, None, self.base.source)
        self.assertEqual(result["latency"], [1])
        self.assertEqual(result["tick_overlap"], {"submitted": 1, "hits": 1})
        self.assertEqual(result["requests"][0]["tick_source"], "stream")
        self.assertEqual(self.base.measurements, [])
        modules["inkling_duplex.live"].MicSource.assert_not_called()
        live.FileSource.assert_called_once_with("synthetic", tail_s=12)
        voice.warm.assert_called_once()
        decoder.close.assert_called_once()
