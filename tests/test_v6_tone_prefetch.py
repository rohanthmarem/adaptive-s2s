import os
import sys
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from inkling_duplex.endpoint_audio import EndpointAudio
from inkling_duplex.tone_reply import ToneReplies
from scripts import v6_tone_generate as greedy
from scripts.v6_phrase_timing import ObservedReply
from scripts.v6_tone_prefetch import PrefetchGenerator, PrefetchReplies
from tests.test_v6_tone_generate import PROMPT, STOPS, Array, Text, checkpoint, numpy_backend


def decisions(stream):
    return [(e.index, e.token_id, e.is_stop, e.finish_reason) for e in stream]


def observed(value, on_read):
    class Scalar(Array):
        def item(self):
            on_read()
            return super().item()

    return Scalar(value)


class Vocabulary:
    all_special_ids = (*STOPS, 248077)

    def decode(self, tokens, *, skip_special_tokens, clean_up_tokenization_spaces):
        if skip_special_tokens or clean_up_tokenization_spaces:
            raise AssertionError("Unexpected token normalization")
        parts = {42: "We can begin.", 7: " This is ready."}
        return "".join(parts[t] for t in tokens)


class PrefetchTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, MLX_ENABLE_TF32="0"))
        runtime = numpy_backend()
        self.enterContext(patch.dict(sys.modules, runtime))
        self.mx = runtime["mlx.core"]
        self.mx.async_eval = Mock()
        self.mx.eval = Mock()
        self.text = Text()
        self.state, self.support = checkpoint()
        self.decoder = SimpleNamespace(text=self.text)
        self.base = greedy.ToneGenerator(self.decoder, self.state, self.support)
        self.prefetch = PrefetchGenerator(self.base)

    def stream(self, cap=12, **kwargs):
        return self.prefetch.stream(PROMPT, 0, STOPS, cap, **kwargs)

    def test_device_choice_feeds_successor_before_either_host_read(self):
        trace = []

        class Upload(Array):
            def __new__(cls, value, dtype=None):
                trace.append("upload")
                return super().__new__(cls, value, dtype)

        self.mx.array = Upload
        self.mx.all = lambda valid: observed(np.all(valid), lambda: trace.append("finite"))
        self.mx.argmax = lambda a, axis: observed(np.argmax(a, axis=axis), lambda: trace.append("choice"))
        self.mx.async_eval.side_effect = lambda *args: trace.append("schedule")
        self.mx.eval.side_effect = lambda *args: trace.append("drain")
        with self.prefetch.stream(PROMPT, None, STOPS, 5) as stream:
            self.assertEqual(trace, [])
            self.assertEqual(next(stream).token_id, 0)
            self.assertEqual(trace, ["upload", "schedule", "schedule", "finite", "choice"])
            self.assertEqual(stream.metrics["pending"], 1)
            self.assertEqual(stream.metrics["discarded"], 0)
            self.assertEqual(next(stream).token_id, 0)
            self.assertEqual(trace[-3:], ["schedule", "finite", "choice"])
            self.assertEqual(next(stream).token_id, STOPS[0])
            self.assertEqual(trace[-4:], ["schedule", "finite", "choice", "drain"])
            self.assertEqual(trace.count("upload"), 1)
            self.assertEqual(list(stream), [])
        self.assertEqual(self.text.model.calls, [(0, PROMPT), (0, [0]), (0, [0]), (0, [STOPS[0]])])
        self.assertEqual(stream.metrics["peak_pending"], 2)
        self.assertEqual(stream.metrics["submitted"], 4)
        self.assertEqual(stream.metrics["published"], 3)
        self.assertEqual(stream.metrics["discarded"], 1)
        self.assertEqual(stream.metrics["pending"], 0)
        self.assertEqual(stream.metrics["drained"], 1)
        self.assertEqual(self.prefetch.last, stream.metrics)

    def test_exact_reference_decisions_for_raw_hard_and_soft_tone(self):
        for cue in (None, 0, 1, 2, 3, [0, 1, 0, 0], np.array([0.6, 0.4, 0, 0], np.float32)):
            with self.subTest(cue=cue):
                with self.base.stream(PROMPT, cue, STOPS, 12) as baseline:
                    expected = decisions(baseline)
                with self.prefetch.stream(PROMPT, cue, STOPS, 12) as candidate:
                    self.assertEqual(decisions(candidate), expected)
                    self.assertTrue(candidate.closed)
                self.assertEqual(candidate.metrics["submitted"], len(expected) + 1)
        self.assertTrue(all(ref() is None for ref in self.text.slots))

    def test_fp32_tie_and_corrected_device_input_match_reference(self):
        self.state["B"][:2, 0] = 1.0001
        generator = PrefetchGenerator(greedy.ToneGenerator(self.decoder, self.state, self.support))
        with generator.stream(PROMPT, 0, STOPS, 2) as stream:
            first = next(stream)
            self.assertEqual(first.token_id, 7)
            self.assertEqual(self.text.model.calls, [(0, PROMPT), (0, [7])])
            self.assertEqual(next(stream).finish_reason, "length")
            self.assertEqual(stream.metrics["discarded"], 0)

    def test_stop_precedes_length_and_no_step_ever_exceeds_the_cap(self):
        for stop_id in STOPS:
            self.text.model.embed_tokens.stop_id = stop_id
            for stop_at, cap in ((1, 1), (1, 10), (2, 2), (3, 2), (4, 1), (3, 192)):
                with self.subTest(stop=stop_id, step=stop_at, cap=cap):
                    self.text.model.stop_after = stop_at
                    with self.stream(cap) as stream:
                        events = list(stream)
                        self.assertEqual(len(events), min(stop_at, cap))
                        self.assertEqual(events[-1].finish_reason, "stop" if stop_at <= cap else "length")
                        self.assertEqual([e.token_id for e in events if e.is_stop], [stop_id] if stop_at <= cap else [])
                        self.assertEqual(stream.metrics["submitted"], min(stop_at + 1, cap))
                        self.assertEqual(stream.metrics["drained"], int(stop_at < cap))
                        self.assertEqual(stream.metrics["peak_pending"], min(cap, 2))
                        self.assertTrue(stream.closed)

    def test_interleaved_streams_snapshot_inputs_and_keep_caches_independent(self):
        prompt = PROMPT.copy()
        stops = STOPS.copy()
        mixture = np.array([1, 0, 0, 0], np.float32)
        with self.prefetch.stream(prompt, mixture, stops, 4) as left, self.stream() as right:
            prompt.clear()
            stops.clear()
            mixture.fill(0)
            self.assertEqual(next(left).token_id, 42)
            self.assertEqual(next(right).token_id, 42)
            left.close()
            left.close()
            self.assertIsNone(self.text.slots[0]())
            self.assertIsNotNone(self.text.slots[1]())
            self.assertEqual(left.metrics["drained"], 1)
            self.assertEqual(decisions(left), [])
            self.assertEqual([event.token_id for event in right], [7, STOPS[0]])
            self.assertIsNone(self.text.slots[1]())
        self.assertEqual(self.text.model.calls[:4], [(0, PROMPT), (0, [42]), (1, PROMPT), (1, [42])])

    def test_requests_use_synchronous_validation_and_explicit_precision(self):
        for prompt, tone, stops, cap in (
            ([], 0, STOPS, 4), ([1] * 225, 0, STOPS, 4), ([248070], 1, STOPS, 1),
            (PROMPT, True, STOPS, 1), (PROMPT, [0.8, 0, 0, 0], STOPS, 1),
            (PROMPT, 0, [], 12), (PROMPT, 0, STOPS, 193),
        ):
            with self.assertRaises(ValueError):
                self.prefetch.stream(prompt, tone, stops, cap)
        with self.assertRaises(TypeError):
            self.stream(current=False)
        with patch.dict(os.environ, MLX_ENABLE_TF32="1"), self.assertRaisesRegex(RuntimeError, "TF32"):
            PrefetchGenerator(self.base)
        with self.assertRaises(TypeError):
            PrefetchGenerator(self.prefetch)
        self.assertEqual(self.text.slots, [])
        self.mx.async_eval.assert_not_called()

    def test_nonfinite_successor_fails_only_when_requested(self):
        def corrupt_next(*args):
            self.text.model.embed_tokens.bad = True

        self.mx.async_eval.side_effect = corrupt_next
        with self.stream() as stream:
            self.assertEqual(next(stream).token_id, 42)
            with self.assertRaisesRegex(FloatingPointError, "Nonfinite"):
                next(stream)
            self.assertTrue(stream.closed)
            self.assertEqual(stream.metrics["published"], 1)
            self.assertIsNone(self.text.slots[0]())
        self.text.model.embed_tokens.bad = False
        self.text.model.stop_after = 1
        with self.stream() as terminal:
            self.assertEqual(decisions(terminal), [(0, STOPS[0], True, "stop")])
            self.assertEqual(terminal.metrics["drained"], 1)

    def test_nonfinite_correction_fails_before_first_publication(self):
        self.state["G"][:2, 0] = [2, -2]
        self.state["B"][0, 0] = np.finfo(np.float32).max
        generator = PrefetchGenerator(greedy.ToneGenerator(self.decoder, self.state, self.support))
        with np.errstate(over="ignore"), generator.stream(PROMPT, 0, STOPS, 1) as stream:
            with self.assertRaises(FloatingPointError):
                next(stream)
            self.assertEqual(stream.metrics["published"], 0)
            self.assertIsNone(self.text.slots[0]())

    def test_consumer_error_and_schedule_failure_drain_before_reuse(self):
        with self.assertRaisesRegex(RuntimeError, "consumer"), self.stream() as stream:
            next(stream)
            raise RuntimeError("consumer")
        self.assertEqual(stream.metrics["drained"], 1)
        self.mx.async_eval.side_effect = [None, ValueError("submission")]
        with self.assertRaisesRegex(ValueError, "submission"), self.stream() as failed:
            next(failed)
        self.assertEqual(failed.metrics["drained"], 1)
        self.assertEqual(failed.metrics["published"], 0)
        self.assertTrue(all(ref() is None for ref in self.text.slots))
        self.mx.async_eval.side_effect = None
        with self.stream(1) as new:
            self.assertEqual(next(new).token_id, 42)

    def test_drain_failure_propagates_but_disposes_cache(self):
        self.mx.eval.side_effect = RuntimeError("device")
        self.text.model.stop_after = 1
        with self.assertRaisesRegex(RuntimeError, "device"), self.stream() as stream:
            next(stream)
        self.assertTrue(stream.closed)
        self.assertEqual(stream.metrics["published"], 0)
        self.assertIsNone(self.text.slots[0]())
        self.mx.eval.assert_called_once()

    def test_invalidation_before_or_between_steps_prevents_new_launch(self):
        live = Event()
        with self.stream(current=live.is_set) as stream:
            self.assertEqual(list(stream), [])
            self.assertTrue(stream.metrics["cancelled"])
            self.mx.async_eval.assert_not_called()
        live.set()
        with self.stream(current=live.is_set) as stream:
            self.assertEqual(next(stream).token_id, 42)
            live.clear()
            self.assertEqual(list(stream), [])
            self.assertEqual(stream.metrics["submitted"], 2)
            self.assertEqual(stream.metrics["published"], 1)
            self.assertEqual(stream.metrics["drained"], 1)

    def test_cancel_during_submission_and_terminal_drain(self):
        with self.stream() as stream:
            self.mx.async_eval.side_effect = lambda *_: stream.cancel()
            self.assertEqual(list(stream), [])
            self.assertEqual(stream.metrics["submitted"], 1)
            self.assertEqual(stream.metrics["drained"], 1)
        self.mx.async_eval.side_effect = None
        self.text.model.stop_after = 1
        with self.stream() as stream:
            self.mx.eval.side_effect = lambda *_: stream.cancel()
            self.assertEqual(list(stream), [])
            self.assertTrue(stream.metrics["cancelled"])
            self.assertEqual(stream.metrics["published"], 0)
            self.assertEqual(stream.metrics["drained"], 1)

    def test_remote_cancel_while_reading_disposes_on_owner_and_yields_nothing(self):
        entered, release = Event(), Event()
        streams = []

        def block():
            entered.set()
            if not release.wait(3):
                raise AssertionError("Timed out waiting for cancellation")

        def consume():
            with self.stream() as stream:
                streams.append(stream)
                return list(stream)

        self.mx.all = lambda valid: observed(np.all(valid), block)
        with ThreadPoolExecutor(max_workers=1) as worker:
            future = worker.submit(consume)
            try:
                self.assertTrue(entered.wait(3))
                stream, = streams
                with self.assertRaisesRegex(RuntimeError, "decoding thread"):
                    stream.close()
                stream.cancel()
            finally:
                release.set()
            self.assertEqual(future.result(timeout=3), [])
        self.assertEqual(stream.metrics["submitted"], 2)
        self.assertEqual(stream.metrics["published"], 0)
        self.assertTrue(stream.closed)
        self.assertIsNone(self.text.slots[0]())

    def test_cancel_during_event_construction_wins_before_publication(self):
        event = greedy.TokenEvent
        for explicit in (True, False):
            live = Event()
            live.set()
            with self.stream(current=live.is_set) as stream:
                def revoke(**fields):
                    if explicit:
                        stream.cancel()
                    else:
                        live.clear()
                    return event(**fields)

                with patch.object(greedy, "TokenEvent", side_effect=revoke):
                    self.assertEqual(list(stream), [])
                self.assertEqual(stream.metrics["published"], 0)
                self.assertEqual(stream.metrics["drained"], 1)

    def test_timings_charge_final_drain_and_exclude_consumer_pause_from_active(self):
        now = 0

        def tick(ns):
            nonlocal now
            now += ns

        self.mx.async_eval.side_effect = lambda *_: tick(2_000_000)
        self.mx.eval.side_effect = lambda *_: tick(1_000_000)
        self.text.model.stop_after = 2
        with patch.object(greedy, "perf_counter_ns", side_effect=lambda: now), self.stream() as stream:
            first = next(stream)
            tick(1_000_000_000)
            last = next(stream)
        self.assertEqual((first.step_s, first.active_s), (0.004, 0.004))
        self.assertEqual((last.step_s, last.active_s, last.elapsed_s), (0.003, 0.007, 1.007))
        self.assertEqual(stream.metrics["schedule_s"], 0.006)
        self.assertEqual(stream.metrics["drain_s"], 0.001)

    def test_owner_callback_cannot_recursively_consume_or_overfill(self):
        with self.stream(current=lambda: next(stream)) as stream:
            with self.assertRaisesRegex(RuntimeError, "Recursive"):
                next(stream)
        self.assertTrue(stream.closed)
        self.mx.async_eval.assert_not_called()

    def replies(self):
        worker = self.enterContext(ThreadPoolExecutor(max_workers=1))
        agent = ToneReplies(
            worker, None, self.base, lambda **kwargs: PROMPT, Vocabulary(), STOPS, "test",
            control="neutral", audit=True,
        )
        turn = EndpointAudio(np.full(2048, 0.2, np.float32), "Is this ready?", None)
        return turn, agent, PrefetchReplies(agent)

    def test_reply_and_phrase_boundaries_match_the_existing_route(self):
        turn, agent, candidate = self.replies()
        self.assertEqual(agent(turn, lambda: True), "We can begin. This is ready.")
        self.assertEqual(candidate(turn, lambda: True), "We can begin. This is ready.")
        results = []
        for source in (agent, candidate):
            parts = []
            source.deliver_phrases(turn, lambda: True, lambda part, t: parts.append(part))
            results.append(parts)
        self.assertEqual(results, [["We can begin.", "This is ready."]] * 2)
        for fresh, prefetched in zip(agent.measurements, candidate.measurements, strict=True):
            for key in ("status", "generated_count", "phrases", "prompt_sha256", "token_sha256", "limited"):
                self.assertEqual(fresh[key], prefetched[key])
            self.assertEqual(prefetched["prefetch"]["published"], 3)
            self.assertEqual(prefetched["prefetch"]["drained"], 1)
        self.assertIs(agent.generator, self.base)
        self.assertTrue(all(ref() is None for ref in self.text.slots))

    def test_d27_recorder_never_observes_the_discarded_decision(self):
        turn, _, candidate = self.replies()
        observed_reply = ObservedReply(candidate)
        parts = []

        def accept(text, elapsed):
            parts.append(text)
            return True

        observed_reply.deliver_phrases(turn, lambda: True, accept)
        self.assertEqual(observed_reply.decisions.prompt, PROMPT)
        self.assertEqual([event.token_id for event in observed_reply.decisions.events], [42, 7, STOPS[0]])
        self.assertEqual(observed_reply.offers, [("We can begin.", 2), ("This is ready.", 3)])
        self.assertEqual(parts, ["We can begin.", "This is ready."])
        self.assertEqual(candidate.generator.last["submitted"], 4)
        self.assertEqual(candidate.generator.last["published"], 3)

    def test_d27_refusal_does_not_publish_the_pending_stop(self):
        turn, _, candidate = self.replies()
        observed_reply = ObservedReply(candidate)
        observed_reply.deliver_phrases(turn, lambda: True, lambda text, elapsed: False)
        self.assertEqual([event.token_id for event in observed_reply.decisions.events], [42, 7])
        self.assertEqual(observed_reply.offers, [])
        self.assertEqual(candidate.generator.last["submitted"], 3)
        self.assertEqual(candidate.generator.last["published"], 2)
        self.assertEqual(candidate.generator.last["discarded"], 1)

    def test_parent_invalidation_prevents_publication_and_next_graph(self):
        turn, agent, candidate = self.replies()
        self.mx.async_eval.side_effect = lambda *_: agent.invalidate()
        submit = Mock()
        candidate.deliver_phrases(turn, lambda: True, submit)
        submit.assert_not_called()
        row, = candidate.measurements
        self.assertEqual(row["status"], "revoked")
        self.assertEqual(row["generated_count"], 0)
        self.assertTrue(row["prefetch"]["cancelled"])
        self.assertEqual(row["prefetch"]["submitted"], 1)
        self.assertEqual(row["prefetch"]["drained"], 1)
        self.assertIsNone(self.text.slots[0]())
        self.mx.async_eval.side_effect = None
        self.assertEqual(candidate(turn, lambda: True), "We can begin. This is ready.")

    def test_barge_in_or_refusal_at_first_offer_discards_pending_stop(self):
        turn, _, candidate = self.replies()
        for refuse in (True, False):
            parts = []

            def offer(part, elapsed):
                parts.append(part)
                if refuse:
                    return False
                candidate.invalidate()
                return True

            candidate.deliver_phrases(turn, lambda: True, offer)
            row = candidate.measurements[-1]
            self.assertEqual(parts, ["We can begin."])
            self.assertEqual(row["status"], "revoked")
            self.assertEqual(row["generated_count"], 2)
            self.assertEqual(row["prefetch"]["submitted"], 3)
            self.assertEqual(row["prefetch"]["published"], 2)
            self.assertEqual(row["prefetch"]["drained"], 1)
            self.assertIsNone(self.text.slots[-1]())

    def test_forbidden_special_is_blocked_without_leaking_its_successor(self):
        turn, _, candidate = self.replies()
        self.text.model.stop_after = 1
        self.text.model.embed_tokens.stop_id = 248077
        submit = Mock()
        candidate.deliver_phrases(turn, lambda: True, submit)
        submit.assert_not_called()
        row, = candidate.measurements
        self.assertEqual(row["status"], "blocked")
        self.assertEqual(row["generated_count"], 1)
        self.assertEqual(row["prefetch"]["drained"], 1)

    def test_reply_adapter_does_not_retain_the_decoder_after_session_exit(self):
        turn, agent, _ = self.replies()
        agent.generator = greedy.ToneGenerator(self.decoder, self.state, self.support)
        owner = weakref.ref(agent.generator)
        candidate = PrefetchReplies(agent)
        self.assertIsNotNone(candidate(turn, lambda: True))
        agent.invalidate()
        agent.generator = None
        self.assertIsNone(owner())
        self.assertIsNone(candidate(turn, lambda: True))
        with self.assertRaisesRegex(RuntimeError, "session has ended"):
            candidate.generator.stream(PROMPT, 0, STOPS, 5)
