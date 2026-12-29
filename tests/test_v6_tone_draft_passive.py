import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from scripts import v6_tone_draft as draft
from scripts import v6_tone_draft_passive as passive


class StreamTests(unittest.TestCase):
    def test_foreign_backend_is_cancelled_if_attach_fails(self):
        clock = Mock()
        clock.begin.return_value.turn.decoder._stream = object()
        with self.assertRaises(ValueError):
            passive.ObservedClock(clock, draft.Observer()).begin()
        clock.begin.return_value.cancel.assert_called_once_with()

    def test_listener_failure_cannot_leak_a_turn(self):
        clock = Mock()
        stream = clock.begin.return_value.turn.decoder._stream
        stream._handle = 15
        stream.add_listener.side_effect = RuntimeError("fixture")
        with self.assertRaises(RuntimeError):
            passive.ObservedClock(clock, draft.Observer()).begin()
        clock.begin.return_value.cancel.assert_called_once_with()

    def test_decline_does_not_admit_data_loss_or_worker_failure(self):
        clean = dict(status="ok", error=None, consumed=15873, received=15873)
        for delta in (
            {"status": "timeout"}, {"error": "bad"}, {"consumed": 15872},
            {"received": 15872}, {"status": "superseded"}, {"status": "decoder_error"},
        ):
            with self.assertRaises(ValueError):
                passive.stream_status(clean | delta, 15873, False)
        with self.assertRaises(ValueError):
            passive.stream_status(clean, 15873, False)
        self.assertEqual(passive.stream_status(clean, 15873, True), "ok")
        missing = clean | {"status": "no_path"}
        self.assertEqual(passive.stream_status(missing, 15873, False), "no_path")
        with self.assertRaises(ValueError):
            passive.stream_status(missing, 15873, True)

    def test_attached_listener_only_observes_original_push_and_finalization(self):
        clock, watch = Mock(), Mock()
        source = clock.begin.return_value
        source.size = 1536
        source.digest = hashlib.sha256(bytes(1536 * 4))
        stream = source.turn.decoder._stream
        source.stream.last = [42]
        wrapper = passive.ObservedClock(clock, watch)
        observed = wrapper.begin()
        frame = object()
        observed.push(frame)
        watch.attach.assert_called_once_with(stream)
        stream.update_transcription.assert_not_called()
        source.push.assert_called_once_with(frame)
        watch.committed.assert_called_once_with(1536, source.digest.digest(), [42])
        self.assertIs(observed.finish_text(), source.finish_text.return_value)
        self.assertIs(observed.finish(), source.finish.return_value)
        observed.cancel()
        wrapper.close()
        for method in (source.finish_text, source.finish, source.cancel, clock.close):
            method.assert_called_once_with()

    def test_control_keeps_final_without_an_event_listener_or_a_replay(self):
        clock = Mock()
        turn = clock.begin.return_value
        wrapper = passive.ObservedClock(clock, None)
        control = wrapper.begin()
        control.push(b"x")
        turn.push.assert_called_once_with(b"x")
        turn.turn.decoder._stream.add_listener.assert_not_called()
        self.assertIs(control.finish(), turn.finish.return_value)
        self.assertIs(wrapper.final, turn.finish.return_value)
        with self.assertRaises(ValueError):
            wrapper.begin()
        clock.begin.assert_called_once_with()
        turn.finish.assert_called_once_with()

    def test_equal_decline_status_does_not_hide_a_different_transcript(self):
        endpoint = passive._Endpoint((1, 5, 2), None, 0, 0)
        turns = [dict(status="no_path", start_sample=1, error=None, received=4, consumed=4)]
        pcm = memoryview(bytes(20)).cast("f")

        def decline(text):
            speech = SimpleNamespace(text=text, words=())
            original = SimpleNamespace(status="no_path", speech=speech)
            return passive._evidence(endpoint, turns, None, pcm, None, original)

        a = draft.Pass("A", decline("first"), None, 0, 0, 0, 0, 0)
        b = draft.Pass("B", decline("second"), ("declined", None), 0, 0, 0, 0, 0)
        with self.assertRaises(ValueError):
            draft.Totals().pair(a, b)

    def test_no_extra_tone_read_or_padding(self):
        reader = Mock()
        origin = reader.stream.return_value
        first, second, tail = object(), object(), object()
        origin.push.side_effect = [first, second]
        stream = passive.ObservedReader(reader).stream()
        self.assertIsNone(stream.last)
        self.assertIs(stream.push(b"a"), first)
        self.assertIs(stream.push(b"b"), second)
        self.assertIs(stream.last, second)
        self.assertEqual(origin.push.call_count, 2)
        self.assertIs(stream.finish(tail), origin.finish.return_value)
        origin.finish.assert_called_once_with(tail)


class TimelineTests(unittest.TestCase):
    class Timer:
        def __init__(self):
            self.ns = 0

        def now(self):
            return self.ns

        def wait(self, seconds):
            self.ns += round(seconds * 1e9)

    def timeline(self, endpoint=True, observed=True):
        clock = self.Timer()
        log = []
        pcm = list(range(25 * 512))
        capture, taker, vad = Mock(), Mock(), Mock()
        watch = Mock() if observed else None
        taker.turn_start = 0.0
        taker.last_voice = 3 * 0.032
        vad.feed.side_effect = lambda frame: frame[0]

        def step(t, p, frame_s, active, elapsed):
            self.assertEqual((frame_s, active, elapsed), (0.032, False, 0.0))
            self.assertEqual(p, round(t * 16000) - 512)
            taker.turn_open = not endpoint or round(t * 16000) != 22 * 512
            log.append(("step", clock.ns))
            if taker.turn_open:
                taker.last_voice = min(0.096, t)
                return []
            return [SimpleNamespace(kind="endpoint", start=0.0, end=t)]

        taker.step.side_effect = step
        if watch:
            watch.frame.side_effect = lambda *args: log.append(("offer_check", clock.ns))
            watch.seal.side_effect = lambda when: log.append(("seal", when))
        capture.advance.side_effect = lambda *args: log.append(("advance", clock.ns))
        capture.resolve.side_effect = lambda *args: log.append(("resolve", clock.ns))
        result = passive.play(pcm, vad, taker, capture, watch, now=clock.now, wait=clock.wait)
        return result, log, capture

    def test_no_endpoint_cannot_fabricate_a_final(self):
        result, _, capture = self.timeline(endpoint=False)
        self.assertIsNone(result.bounds)
        capture.resolve.assert_not_called()
        capture.reset.assert_called_once_with()

    def test_no_endpoint_cannot_hide_dropped_samples_or_cancelled_worker_errors(self):
        result, _, _ = self.timeline(endpoint=False)
        clean = dict(status="cancelled", error=None, received=4096, consumed=4096, start_sample=0)
        for invalid in (
            [clean, clean],
            [clean | {"consumed": 3584}],
            [clean | {"error": "ReleaseFailure"}],
            [clean | {"status": "timeout"}],
        ):
            with self.assertRaises(ValueError):
                passive._evidence(result, invalid, None, None, None)
        self.assertEqual(passive._evidence(result, [], None, None, None).status, "no_endpoint")

    def test_observation_never_refeeds_frames_or_moves_the_endpoint(self):
        reference, direct, _ = self.timeline(observed=False)
        trial, observed, capture = self.timeline()
        self.assertEqual(reference.bounds, trial.bounds)
        self.assertEqual(trial.bounds, (0, int(22 * 0.032 * 16000), 1536))
        self.assertEqual(direct, [x for x in observed if x[0] not in ("seal", "offer_check")])
        self.assertEqual(observed[-3:], [("step", 704000000), ("seal", 704000000), ("resolve", 704000000)])
        self.assertEqual(observed[:3], [("step", 32000000), ("offer_check", 32000000), ("advance", 32000000)])
        self.assertEqual(capture.advance.call_count, 21)
        capture.resolve.assert_called_once()
        self.assertEqual(capture.resolve.call_args.args[2], list(range(trial.bounds[1])))


class InventoryTests(unittest.TestCase):
    def test_only_original_validation_waveforms_can_enter(self):
        rows = [
            dict(split="val", speaker=i % 13, script_id=i % 2, audio_path=str(i))
            for i in range(50)
        ]
        lock = {"source": {"full_waveforms": "c" * 64}}
        pins = dict(lock["source"])
        for bad in (
            rows[:49], [*rows[:-1], rows[1]], [rows[0] | {"split": "test"}, *rows[1:]],
            [row | {"speaker": "other"} for row in rows],
        ):
            with self.assertRaises(ValueError):
                passive.check_panel(bad, pins, lock)
        with self.assertRaises(ValueError):
            passive.check_panel(rows, {"full_waveforms": "b" * 64}, lock)
        passive.check_panel(rows, pins, lock)

    def test_incomplete_attempt_is_closed_without_logging_exception_payload(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "dry"
            task = Mock(side_effect=ValueError("fixture-private-identifier"))
            with self.assertRaises(ValueError):
                passive.execute(output, {"study": "D30"}, task)
            self.assertEqual({p.name for p in output.iterdir()}, {"start.json", "failure.json"})
            self.assertNotIn("fixture-private", (output / "failure.json").read_text())
            with self.assertRaises(FileExistsError):
                passive.execute(output, {"study": "D30"}, task)
            task.assert_called_once()

    def test_receipt_requires_the_complete_aggregate(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "dry"
            with self.assertRaises(ValueError):
                passive.execute(output, {"study": "D30"}, lambda totals: {"gate_passed": True})
            self.assertFalse((output / "result.json").exists())
            self.assertFalse(json.loads((output / "failure.json").read_bytes())["gate_passed"])
