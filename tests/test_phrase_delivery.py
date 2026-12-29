import json
import threading
import unittest
from types import SimpleNamespace

import numpy as np

from inkling_duplex.phrase_delivery import MAX_PHRASES, Delivered, speak


def active():
    return True


def phrases(*texts):
    def deliver(turn, current, submit):
        for index, text in enumerate(texts):
            if not submit(text, index / 10):
                return

    return SimpleNamespace(deliver_phrases=deliver)


class Voice:
    def __init__(self):
        self.calls = []
        self.workers = []
        self.starts = [threading.Event(), threading.Event()]
        self.buffer = np.empty(3, np.float32)

    def synthesize(self, phrase):
        self.calls.append(phrase)
        self.workers.append(threading.current_thread())
        self.buffer.fill(len(self.calls))
        if len(self.calls) <= len(self.starts):
            self.starts[len(self.calls) - 1].set()
        return self.buffer


class PhraseDeliveryTests(unittest.TestCase):
    def check_recording(self, result, voice, texts):
        self.assertIsInstance(result, Delivered)
        self.assertEqual(voice.calls, texts)
        self.assertEqual(len(set(voice.workers)), 1)
        self.assertIsNot(voice.workers[0], threading.current_thread())
        self.assertFalse(voice.workers[0].is_alive())
        voice.buffer.fill(-1)
        self.assertEqual(result.samples.dtype, np.float32)
        np.testing.assert_array_equal(result.samples, np.repeat(np.arange(1, len(texts) + 1), 3))
        m = result.metrics
        json.dumps(m, allow_nan=False)
        self.assertEqual(m["sample_rate"], 24000)
        self.assertEqual(m["phrase_count"], len(texts))
        self.assertEqual(m["synth_count"], len(texts))
        self.assertFalse(m["cancelled"])
        self.assertFalse(m["backpressure"])
        self.assertLessEqual(0, m["first_offer_s"])
        self.assertLessEqual(m["first_offer_s"], m["first_submit_s"])
        self.assertLessEqual(m["first_submit_s"], m["first_synth_s"])
        self.assertLessEqual(m["first_synth_s"], m["first_pcm_s"])
        self.assertEqual(m["first_pcm_s"], m["first_nonzero_pcm_s"])
        self.assertLessEqual(m["first_pcm_s"], m["wall_s"])
        self.assertLessEqual(m["generation_s"], m["wall_s"])
        self.assertLessEqual(0, m["synthesis_s"])

    def test_early_overlaps_generation_and_copies_reused_buffers(self):
        turn = object()
        voice = Voice()
        texts = ["Yes.", "Yes.", "What else?"]

        def deliver(request, current, submit):
            self.assertIs(turn, request)
            for i, phrase in enumerate(texts):
                self.assertTrue(current())
                self.assertTrue(submit(phrase, 11.0))
                if i < 2:
                    self.assertTrue(voice.starts[i].wait(2))

        result = speak(SimpleNamespace(deliver_phrases=deliver), turn, voice, active)
        self.check_recording(result, voice, texts)
        self.assertEqual(result.metrics["first_elapsed_s"], 11.0)
        self.assertLessEqual(result.metrics["first_pcm_s"], result.metrics["generation_s"])

    def test_delayed_keeps_same_chunks_but_seals_provider_before_rendering(self):
        voice = Voice()
        texts = ["Yes.", "Yes.", "What else?"]
        saved = []

        def deliver(turn, current, submit):
            saved.extend([current, submit])
            for text in texts:
                self.assertTrue(submit(text, 0.2))
            self.assertFalse(voice.calls)

        def synthesize(text):
            current, submit = saved
            self.assertFalse(current())
            self.assertFalse(submit("Late callback.", 1.0))
            return voice.synthesize(text)

        provider = SimpleNamespace(deliver_phrases=deliver)
        result = speak(provider, None, SimpleNamespace(synthesize=synthesize), active, mode="delayed")
        self.check_recording(result, voice, texts)
        m = result.metrics
        self.assertLessEqual(m["first_offer_s"], m["generation_s"])
        self.assertLessEqual(m["generation_s"], m["first_submit_s"])

    def test_complete_calls_only_whole_reply_path(self):
        voice = Voice()
        turn = object()

        def provider(request, current):
            self.assertIs(turn, request)
            self.assertTrue(current())
            self.assertEqual(voice.calls, [])
            return "One. Two."

        result = speak(provider, turn, voice, active, mode="complete")
        self.check_recording(result, voice, ["One. Two."])
        self.assertLessEqual(result.metrics["generation_s"], result.metrics["first_submit_s"])

    def test_same_provider_routes_one_path_per_turn(self):
        modes = []

        class Both:
            def __call__(self, turn, current):
                modes.append(("call", turn))
                return "One. Two."

            def deliver_phrases(self, turn, current, submit):
                modes.append(("phrases", turn))
                submit("One.", 0.1)
                submit("Two.", 0.2)

        provider = Both()
        for mode in ("early", "delayed", "complete"):
            voice = Voice()
            result = speak(provider, mode, voice, active, mode=mode)
            self.check_recording(result, voice, ["One. Two."] if mode == "complete" else ["One.", "Two."])
        self.assertEqual(modes, [("phrases", "early"), ("phrases", "delayed"), ("call", "complete")])

    def test_complete_rechecks_owner_after_provider_returns(self):
        valid = threading.Event()
        valid.set()

        def provider(turn, current):
            self.assertTrue(current())
            valid.clear()
            return "Too late."

        voice = Voice()
        result = speak(provider, None, voice, valid.is_set, mode="complete")
        self.assertTrue(result.metrics["cancelled"])
        self.assertEqual(result.samples.size, 0)
        self.assertEqual(voice.calls, [])

    def test_abstention_has_no_invented_clocks(self):
        for mode in ("early", "delayed", "complete"):
            with self.subTest(mode=mode):
                provider = (lambda turn, current: None) if mode == "complete" else phrases()
                result = speak(provider, None, None, active, mode=mode)
                self.assertEqual(result.samples.shape, (0,))
                self.assertEqual(result.samples.dtype, np.float32)
                self.assertFalse(result.metrics["cancelled"])
                self.assertEqual(result.metrics["phrase_count"], 0)
                for key in ("first_offer_s", "first_submit_s", "first_synth_s", "first_pcm_s"):
                    self.assertIsNone(result.metrics[key])

    def test_cancelled_before_call_never_enters_provider_or_voice(self):
        for mode in ("early", "delayed", "complete"):
            with self.subTest(mode=mode):
                result = speak(None, None, None, lambda: False, mode=mode)
                self.assertTrue(result.metrics["cancelled"])
                self.assertIsNone(result.metrics["generation_s"])
                self.assertEqual(result.samples.size, 0)

    def test_cancel_latches_and_discards_running_and_queued_audio(self):
        valid = threading.Event()
        valid.set()
        started = threading.Event()
        interrupted = threading.Event()
        calls = []

        def deliver(turn, current, submit):
            self.assertTrue(submit("First.", 0.1))
            self.assertTrue(started.wait(2))
            self.assertTrue(submit("Second.", 0.2))
            valid.clear()
            self.assertFalse(current())
            valid.set()
            self.assertFalse(current())
            self.assertFalse(submit("Late.", 0.3))

        def synthesize(text):
            calls.append(text)
            started.set()
            self.assertTrue(interrupted.wait(2))
            return np.ones(4, np.float32)

        voice = SimpleNamespace(synthesize=synthesize, cancel=interrupted.set)
        result = speak(SimpleNamespace(deliver_phrases=deliver), None, voice, valid.is_set)
        self.assertEqual(calls, ["First."])
        self.assertTrue(result.metrics["cancelled"])
        self.assertFalse(result.metrics["backpressure"])
        self.assertIsNone(result.metrics["first_pcm_s"])
        self.assertEqual(result.samples.size, 0)

    def test_revocation_during_drain_interrupts_voice_after_provider_exit(self):
        valid = threading.Event()
        valid.set()
        interrupted = threading.Event()

        def synthesize(text):
            valid.clear()
            self.assertTrue(interrupted.wait(2))
            return np.empty(0, np.float32)

        voice = SimpleNamespace(synthesize=synthesize, cancel=interrupted.set)
        result = speak(phrases("Wait."), None, voice, valid.is_set, mode="delayed")
        self.assertTrue(result.metrics["cancelled"])
        self.assertEqual(result.samples.size, 0)

    def test_cancel_after_pcm_discards_prior_recording(self):
        valid = threading.Event()
        valid.set()
        voice = Voice()

        def synthesize(text):
            if text == "Second.":
                valid.clear()
            return voice.synthesize(text)

        provider = phrases("First.", "Second.", "Never.")
        speaker = SimpleNamespace(synthesize=synthesize)
        result = speak(provider, None, speaker, valid.is_set, mode="delayed")
        self.assertEqual(voice.calls, ["First.", "Second."])
        self.assertIsNotNone(result.metrics["first_pcm_s"])
        self.assertTrue(result.metrics["cancelled"])
        self.assertEqual(result.samples.shape, (0,))

    def test_old_callbacks_cannot_publish_into_following_turn(self):
        prior = []
        voice = Voice()

        def deliver(turn, current, submit):
            if prior:
                old_current, old_submit = prior
                self.assertFalse(old_current())
                self.assertFalse(old_submit("Stale.", 4.0))
                self.assertFalse(old_submit(None, -1))
            else:
                prior.extend((current, submit))
            self.assertTrue(submit(turn, 0.1))

        provider = SimpleNamespace(deliver_phrases=deliver)
        first = speak(provider, "First.", voice, active)
        second = speak(provider, "Second.", voice, active)
        self.assertEqual(voice.calls, ["First.", "Second."])
        np.testing.assert_array_equal(first.samples, np.ones(3, np.float32))
        np.testing.assert_array_equal(second.samples, np.full(3, 2, np.float32))
        self.assertTrue(all(not worker.is_alive() for worker in voice.workers))

    def test_backpressure_rejects_turn_without_partial_recording(self):
        def deliver(turn, current, submit):
            for i in range(MAX_PHRASES):
                self.assertTrue(submit("Accepted.", i))
            self.assertFalse(submit("Overflow.", MAX_PHRASES))
            self.assertFalse(current())
            self.assertFalse(submit("Retry.", MAX_PHRASES + 1))

        result = speak(SimpleNamespace(deliver_phrases=deliver), None, None, active, mode="delayed")
        self.assertTrue(result.metrics["cancelled"])
        self.assertTrue(result.metrics["backpressure"])
        self.assertEqual(result.metrics["phrase_count"], MAX_PHRASES)
        self.assertIsNone(result.metrics["first_submit_s"])
        self.assertEqual(result.samples.size, 0)

    def test_silent_buffer_is_distinct_from_nonzero_audio(self):
        voice = SimpleNamespace(synthesize=lambda text: np.zeros(2, np.float32))
        result = speak(phrases("Wait."), None, voice, active)
        self.assertIsNotNone(result.metrics["first_pcm_s"])
        self.assertIsNone(result.metrics["first_nonzero_pcm_s"])
        self.assertEqual(result.samples.size, 2)

    def test_invalid_mode_never_calls_provider(self):
        with self.assertRaisesRegex(ValueError, "delivery"):
            speak(None, None, None, active, mode="unknown")

    def test_malformed_phrase_and_provider_time_do_not_reach_voice(self):
        for text, elapsed in (
            (None, 0), ("", 0), ("  \n", 0), ("incomplete\ufffd", 0), (b"text", 0),
            ("Hello", -1), ("Hello", True), ("Hello", "1"), ("Hello", np.nan), ("Hello", np.inf),
        ):
            with self.subTest(text=text, elapsed=elapsed):
                def deliver(turn, current, submit):
                    submit(text, elapsed)

                voice = Voice()
                with self.assertRaises(ValueError):
                    speak(SimpleNamespace(deliver_phrases=deliver), None, voice, active)
                self.assertEqual(voice.calls, [])

    def test_returning_a_string_after_submitting_is_not_a_second_submission(self):
        def deliver(turn, current, submit):
            self.assertTrue(submit("Once.", 0.1))
            return "Once."

        voice = Voice()
        with self.assertRaisesRegex(ValueError, "return None"):
            speak(SimpleNamespace(deliver_phrases=deliver), None, voice, active, mode="delayed")
        self.assertEqual(voice.calls, [])

    def test_voice_must_return_finite_mono_float32(self):
        for result in (
            None, [], np.zeros(2), np.empty(0, np.float32), np.ones((1, 2), np.float32),
            np.array([np.nan], np.float32), np.array([np.inf], np.float32),
            np.ma.array([1.0, 2.0], dtype=np.float32, mask=[False, True]),
        ):
            with self.subTest(result=result):
                voice = SimpleNamespace(synthesize=lambda text: result)
                with self.assertRaisesRegex(ValueError, "PCM"):
                    speak(phrases("Hello."), None, voice, active)

    def test_provider_failure_never_releases_held_chunks_or_callbacks(self):
        retained = []
        voice = Voice()

        def deliver(turn, current, submit):
            retained.extend([current, submit])
            submit("Early.", 0.0)
            raise RuntimeError("generator failed")

        with self.assertRaisesRegex(RuntimeError, "generator failed"):
            speak(SimpleNamespace(deliver_phrases=deliver), None, voice, active, mode="delayed")
        self.assertEqual(voice.calls, [])
        self.assertFalse(retained[0]())
        self.assertFalse(retained[1]("Late.", 0.1))

    def test_voice_failure_stops_processing_and_surfaces_on_calling_thread(self):
        calls = []
        workers = []
        failure = RuntimeError("voice failed")

        def synthesize(text):
            workers.append(threading.current_thread())
            calls.append(text)
            raise failure

        speaker = SimpleNamespace(synthesize=synthesize)
        with self.assertRaises(RuntimeError) as raised:
            speak(phrases("One.", "Two."), None, speaker, active, mode="delayed")
        self.assertIs(raised.exception, failure)
        self.assertEqual(calls, ["One."])
        self.assertFalse(workers[0].is_alive())

    def test_ownership_failure_is_not_an_abstention(self):
        def broken():
            raise LookupError("revision missing")

        with self.assertRaisesRegex(LookupError, "revision missing"):
            speak(None, None, None, broken)

    def test_preserves_concurrent_provider_voice_and_shutdown_exceptions(self):
        began = threading.Event()
        aborted = threading.Event()
        workers = []

        def deliver(turn, current, submit):
            submit("Running.", 0.0)
            self.assertTrue(began.wait(2))
            raise RuntimeError("provider")

        def synthesize(text):
            workers.append(threading.current_thread())
            began.set()
            self.assertTrue(aborted.wait(2))
            raise ValueError("voice")

        def cancel():
            aborted.set()
            raise LookupError("cancellation")

        provider = SimpleNamespace(deliver_phrases=deliver)
        voice = SimpleNamespace(synthesize=synthesize, cancel=cancel)
        with self.assertRaises(ExceptionGroup) as raised:
            speak(provider, None, voice, active)
        messages = [str(exc) for exc in raised.exception.exceptions]
        self.assertCountEqual(messages, ["provider", "voice", "cancellation"])
        self.assertFalse(workers[0].is_alive())
