import unittest
from concurrent.futures import FIRST_COMPLETED, CancelledError, ThreadPoolExecutor, wait
from contextvars import ContextVar
from queue import Full
from threading import Event, current_thread
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from inkling_duplex.phrase_delivery import speak
from inkling_duplex.speech import KokoroOnnxVoice, _speech_current
from inkling_duplex.spoken_reply import SpokenReply
from inkling_duplex.voice_worker import VoiceWorker


def expect(event):
    if not event.wait(3):
        raise AssertionError("Timed out waiting for the voice handshake")


class Voice:
    def __init__(self):
        self._ready = False
        self.calls = []
        self.owners = []
        self.cancelled = Event()
        self.buffer = np.zeros(3, np.float32)

    def warm(self):
        self.owners.append(current_thread())
        self._ready = True

    def synthesize(self, text, style=None):
        self.owners.append(current_thread())
        self.calls.append((text, style))
        self.buffer.fill(len(self.calls))
        return self.buffer

    def cancel(self):
        self.cancelled.set()


class Blocking(Voice):
    def __init__(self):
        super().__init__()
        self.started = Event()
        self.finish = Event()
        self.interrupts = 0

    def synthesize(self, text, style=None):
        samples = super().synthesize(text, style)
        if text == "wait":
            self.started.set()
            expect(self.finish)
        return samples

    def cancel(self):
        self.interrupts += 1
        self.cancelled.set()
        self.finish.set()


class Speech:
    def __call__(self, turn, current):
        return "We can begin. This is ready."

    def deliver_phrases(self, turn, current, submit):
        splitter = SpokenReply()
        for snapshot, reason in (
            ("We can begin.", None),
            ("We can begin. This is ready.", None),
            ("We can begin. This is ready.", "stop"),
        ):
            for phrase in splitter.feed(snapshot, reason):
                if not current() or not submit(phrase, 0.1):
                    return


class VoiceWorkerTests(unittest.TestCase):
    def test_same_owner_warms_once_renders_and_joins(self):
        voice = Voice()
        style = object()
        with VoiceWorker(voice) as worker:
            worker.warm()
            worker.warm()
            first = worker.synthesize("first", style=style)
            second = worker.synthesize("second")
            self.assertEqual(voice.calls, [("first", style), ("second", None)])
            self.assertEqual(len(voice.owners), 3)
            self.assertEqual(len(set(voice.owners)), 1)
            self.assertIsNot(voice.owners[0], current_thread())
            np.testing.assert_array_equal(first, np.ones(3))
            np.testing.assert_array_equal(second, np.full(3, 2))
        self.assertFalse(voice.owners[0].is_alive())
        self.assertFalse(voice.cancelled.is_set())
        worker.close()
        worker.cancel()
        with self.assertRaises(RuntimeError):
            worker.synthesize("closed")
        with self.assertRaises(RuntimeError):
            worker.warm()

    def test_rejects_warmed_voice_and_invalid_queue_sizes(self):
        voice = Voice()
        voice.warm()
        with self.assertRaisesRegex(ValueError, "fresh"):
            VoiceWorker(voice)
        for capacity in (True, 0, -1, 1.5):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                VoiceWorker(Voice(), capacity=capacity)

    def test_real_kokoro_adapter_with_in_memory_backend(self):
        voice = object.__new__(KokoroOnnxVoice)
        voice._ready = voice._contour = False
        voice.speed = 1.0
        voice.voice = "af_heart"
        calls = []

        def synthesize(text, controls, *, is_current):
            calls.append((text, controls.voice, controls.speed, is_current(), current_thread()))
            return np.ones(4, np.float32), 24000

        voice.tts = SimpleNamespace(synthesize=synthesize, cancel=Mock())
        with VoiceWorker(voice) as worker:
            worker.warm()
            self.assertEqual(worker.synthesize("").size, 0)
            out = worker.synthesize("Speak.", style=SimpleNamespace(speed=1.1))
        self.assertEqual(len(calls), 2)
        self.assertIs(calls[0][-1], calls[1][-1])
        self.assertEqual(calls[1][:-1], ("Speak.", "af_heart", 1.1, True))
        np.testing.assert_array_equal(out, np.ones(4))

    def test_spoken_splitter_and_three_delivery_modes_share_one_owner(self):
        voice = Voice()
        with VoiceWorker(voice) as worker:
            worker.warm()
            for i, mode in enumerate(("early", "delayed", "complete")):
                result = speak(Speech(), object(), worker, lambda: True, mode=mode)
                end = 2 * i + (1 if mode == "complete" else 2)
                self.assertEqual(result.metrics["synth_count"], end - 2 * i)
                np.testing.assert_array_equal(result.samples, np.repeat(np.arange(2 * i + 1, end + 1), 3))
            self.assertEqual(len(set(voice.owners)), 1)
        self.assertEqual([t for t, _ in voice.calls], [
            "We can begin.", "This is ready.", "We can begin.", "This is ready.", "We can begin. This is ready.",
        ])

    def test_queue_bound_cancel_and_immediate_reuse(self):
        voice = Blocking()
        with ThreadPoolExecutor(max_workers=3) as pool, VoiceWorker(voice, capacity=1) as worker:
            active = pool.submit(worker.synthesize, "wait")
            expect(voice.started)
            requests = [pool.submit(worker.synthesize, text) for text in ("a", "b")]
            done, pending = wait(requests, timeout=2, return_when=FIRST_COMPLETED)
            self.assertEqual((len(done), len(pending)), (1, 1))
            with self.assertRaises(Full):
                done.pop().result()
            worker.cancel()
            self.assertEqual(pending.pop().result(timeout=2).size, 0)
            self.assertEqual(active.result(timeout=2).size, 0)
            np.testing.assert_array_equal(worker.synthesize("new"), np.full(3, 2))
            self.assertEqual(voice.calls, [("wait", None), ("new", None)])
            self.assertEqual(voice.interrupts, 1)

    def test_generation_can_submit_the_next_phrase_during_synthesis(self):
        voice = Blocking()

        def offer(turn, current, submit):
            self.assertTrue(submit("wait", 0.1))
            try:
                expect(voice.started)
                self.assertTrue(current())
                self.assertTrue(submit("next", 0.2))
                self.assertEqual(voice.calls, [("wait", None)])
            finally:
                voice.finish.set()

        with VoiceWorker(voice) as worker:
            worker.warm()
            result = speak(SimpleNamespace(deliver_phrases=offer), object(), worker, lambda: True)
            self.assertFalse(result.metrics["cancelled"])
            self.assertEqual(voice.calls, [("wait", None), ("next", None)])
            self.assertEqual(len(set(voice.owners)), 1)
            np.testing.assert_array_equal(result.samples, [1, 1, 1, 2, 2, 2])

    def test_new_request_waits_for_completion_of_old_cancel(self):
        voice = Blocking()
        release = Event()
        complete = Event()

        def pause_interrupt():
            voice.cancelled.set()
            voice.finish.set()
            expect(release)
            complete.set()

        voice.cancel = pause_interrupt
        with ThreadPoolExecutor(max_workers=3) as pool, VoiceWorker(voice) as worker:
            running = pool.submit(worker.synthesize, "wait")
            expect(voice.started)
            interruption = pool.submit(worker.cancel)
            try:
                expect(voice.cancelled)
                self.assertEqual(running.result(timeout=2).size, 0)
                requests = [pool.submit(worker.synthesize, text) for text in ("c", "d")]
                done, pending = wait(requests, timeout=2, return_when=FIRST_COMPLETED)
                self.assertEqual((len(done), len(pending)), (1, 1))
                self.assertIsInstance(done.pop().exception(), Full)
                self.assertFalse(complete.is_set())
                self.assertEqual(voice.calls, [("wait", None)])
            finally:
                release.set()
            interruption.result(timeout=2)
            self.assertTrue(complete.is_set())
            np.testing.assert_array_equal(pending.pop().result(timeout=2), np.full(3, 2))

    def test_context_and_ownership_propagate_without_leaking(self):
        event = ContextVar("voice_metadata", default=None)
        voice = Voice()
        seen = []

        def render(text):
            seen.append((event.get(), _speech_current.get()()))
            return np.ones(3, np.float32)

        voice.synthesize = render
        with VoiceWorker(voice) as worker:
            stamp = event.set("first")
            try:
                worker.synthesize("first")
            finally:
                event.reset(stamp)
            stale = _speech_current.set(lambda: False)
            try:
                self.assertEqual(worker.synthesize("skip").size, 0)
            finally:
                _speech_current.reset(stale)
            worker.synthesize("last")
        self.assertEqual(seen, [("first", True), (None, True)])

    def test_context_revoked_mid_render_suppresses_pcm_without_backend_cancel(self):
        voice = Blocking()
        with ThreadPoolExecutor(max_workers=1) as pool, VoiceWorker(voice) as worker:
            def revoke():
                expect(voice.started)
                voice.finish.set()

            released = pool.submit(revoke)
            token = _speech_current.set(lambda: not voice.finish.is_set())
            try:
                self.assertEqual(worker.synthesize("wait").size, 0)
            finally:
                _speech_current.reset(token)
            released.result(timeout=2)
            self.assertFalse(voice.cancelled.is_set())

    def test_cancel_during_final_ownership_check_discards_completed_buffer(self):
        voice = Voice()
        caller = current_thread()
        with VoiceWorker(voice) as worker:
            def current():
                if current_thread() is caller:
                    worker.cancel()
                return True

            token = _speech_current.set(current)
            try:
                self.assertEqual(worker.synthesize("late").size, 0)
            finally:
                _speech_current.reset(token)
            self.assertEqual(voice.calls, [("late", None)])
            self.assertFalse(voice.cancelled.is_set())
            np.testing.assert_array_equal(worker.synthesize("next"), np.full(3, 2))

    def test_revocation_in_second_phrase_discards_even_the_first_buffer(self):
        voice = Blocking()
        barge = Event()

        def offer(turn, current, submit):
            for phrase in ("first", "wait", "tail"):
                self.assertTrue(submit(phrase, 0.1))
            expect(voice.started)
            barge.set()

        with VoiceWorker(voice) as worker:
            result = speak(SimpleNamespace(deliver_phrases=offer), object(), worker, lambda: not barge.is_set())
            self.assertEqual(result.samples.size, 0)
            self.assertTrue(result.metrics["cancelled"])
            self.assertEqual(voice.interrupts, 1)
            self.assertEqual(voice.calls, [("first", None), ("wait", None)])
            np.testing.assert_array_equal(worker.synthesize("next"), np.full(3, 3))

    def test_concurrent_close_suppresses_returned_buffer_and_joins(self):
        voice = Blocking()
        worker = VoiceWorker(voice)
        self.addCleanup(worker.close)
        with ThreadPoolExecutor(max_workers=3) as pool:
            running = pool.submit(worker.synthesize, "wait")
            expect(voice.started)
            closers = [pool.submit(worker.close) for _ in range(2)]
            for future in closers:
                future.result(timeout=2)
            self.assertEqual(running.result(timeout=2).size, 0)
        self.assertFalse(voice.owners[0].is_alive())
        self.assertEqual(voice.interrupts, 1)

    def test_cancel_warmup_raises_and_later_request_is_fresh(self):
        voice = Blocking()

        def warm():
            voice.started.set()
            expect(voice.finish)
            voice._ready = True

        voice.warm = warm
        with ThreadPoolExecutor(max_workers=1) as pool, VoiceWorker(voice) as worker:
            job = pool.submit(worker.warm)
            expect(voice.started)
            worker.cancel()
            with self.assertRaises(CancelledError):
                job.result(timeout=2)
            np.testing.assert_array_equal(worker.synthesize("works"), np.ones(3))

    def test_warm_failure_joins_on_context_exit(self):
        voice = Voice()
        voice.warm = lambda: voice.owners.append(current_thread())
        with self.assertRaisesRegex(RuntimeError, "warmup"), VoiceWorker(voice) as worker:
            worker.warm()
        self.assertFalse(voice.owners[0].is_alive())

    def test_backend_failure_and_invalid_pcm_propagate_then_worker_recovers(self):
        voice = Voice()
        voice.synthesize = Mock(side_effect=[OSError("render"), np.array([np.nan], np.float32), np.ones(3, np.float32)])
        with VoiceWorker(voice) as worker:
            with self.assertRaisesRegex(OSError, "render"):
                speak(Speech(), object(), worker, lambda: True, mode="complete")
            with self.assertRaisesRegex(ValueError, "finite"):
                worker.synthesize("bad")
            np.testing.assert_array_equal(worker.synthesize("new"), np.ones(3))

    def test_cancel_exception_does_not_leak_stale_audio_or_block_next_turn(self):
        voice = Blocking()

        def broken():
            voice.finish.set()
            raise OSError("interrupt")

        voice.cancel = broken
        with ThreadPoolExecutor(max_workers=1) as pool, VoiceWorker(voice) as worker:
            job = pool.submit(worker.synthesize, "wait")
            expect(voice.started)
            with self.assertRaisesRegex(OSError, "interrupt"):
                worker.cancel()
            self.assertEqual(job.result(timeout=2).size, 0)
            np.testing.assert_array_equal(worker.synthesize("new"), np.full(3, 2))

    def test_recursive_voice_call_fails_without_deadlocking(self):
        voice = Voice()
        with VoiceWorker(voice) as worker:
            voice.synthesize = worker.synthesize
            with self.assertRaisesRegex(RuntimeError, "Recursive"):
                worker.synthesize("recursive")
            voice.synthesize = lambda _: worker.close()
            with self.assertRaisesRegex(RuntimeError, "Cannot join"):
                worker.synthesize("recursive")
