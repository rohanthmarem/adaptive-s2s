from __future__ import annotations

import unittest
from array import array
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

from scripts import decode_d18_paced as paced
from scripts import decode_d18_shadow_contract as contract
from scripts.decode_d18_capture import Trace
from scripts.decode_d18_pilot_guard import Refused
from tests import test_decode_d18_capture as fixture


class VirtualTime:
    def __init__(self):
        self.current = 0

    def now(self):
        return self.current

    def wait(self, seconds):
        self.current += round(seconds * 1e9)


class PaceTests(unittest.TestCase):
    def test_00_no_unreleased_span(self):
        clock = VirtualTime()
        signal = array("f", range(1536))
        paced_source = paced.Pace(signal, clock.now, clock.wait)
        with self.assertRaises(Refused):
            paced_source.span(0, 0.032)
        stop, due, block = paced_source.advance()
        self.assertEqual((stop, due, len(block), paced_source.ms()), (512, 32, 512, 32))
        self.assertEqual(paced_source.span(0.004, 0.032), signal[64:512])
        with self.assertRaises(Refused):
            paced_source.span(0.032, 0.064)
        clock.current += 90_000_000
        self.assertEqual(paced_source.advance(), (1024, 64, signal[512:1024]))
        self.assertEqual(paced_source.advance(), (1536, 96, signal[1024:]))
        self.assertEqual(paced_source.ms(), 122)
        with self.assertRaises(Refused):
            paced_source.advance()

    def test_01_one_frame_timing_and_size(self):
        with self.assertRaises(Refused):
            paced.Pace(array("f", range(513)))
        with self.assertRaises(Refused):
            paced.Pace(array("f", range(512)), lambda: 0, lambda _: None).advance()


class FinishTests(unittest.TestCase):
    def setUp(self):
        self.wave = array("f", [0.2] * 34496)
        self.trace = Trace("window", 1, 13632, False, None, None, lambda: 3120)
        self.trace.flush_ms = 3012
        self.handle = object()
        self.capture = SimpleNamespace(_turn=self.handle, reset=Mock())
        self.trace.endpoint(self.handle, self.wave, 48128, 38400, 3008)
        self.event = SimpleNamespace(start=0.852, end=3.008)
        self.model = Mock()
        self.model.source.take.return_value = ("output", "stream")
        self.model.side_effect = lambda req, audio, stream: contract.Projection.bind(
            req, {name: contract.digest(name) for name in contract.FIELDS}
        )
        self.asr = SimpleNamespace(calls=0, recognition=Mock(side_effect=self.resolve))
        self.drain = Mock(return_value={
            "status": "ok", "received": len(self.wave), "consumed": len(self.wave), "error": None,
            "seconds": {"flush": 0.04, "align": 0.003},
        })

    def resolve(self, start, end, audio, *, capture):
        self.assertIs(capture, self.capture)
        self.assertIs(audio, self.wave)
        self.assertEqual((start, end), (self.event.start, self.event.end))
        capture._turn = None
        return SimpleNamespace(text="one two", words=(("one", 0, 0.1), ("two", 0.1, 0.2)), joined="", segment="")

    def finish(self):
        return paced.finalize(self.trace, self.event, self.capture, self.asr, self.drain, self.model, 0.25)

    def test_02_one_authoritative_take_after_recognition(self):
        row = self.finish()
        self.assertEqual(row["reason"], "no_observer")
        self.assertTrue(contract.fingerprint(row["projection"]))
        self.asr.recognition.assert_called_once()
        self.model.source.take.assert_called_once_with(self.wave, "one two")
        self.model.assert_called_once()
        self.assertIs(self.model.call_args.args[1], self.wave)
        self.assertEqual(self.model.call_args.args[2], "output")
        self.assertNotIn("one two", repr(row))

    def test_03_native_decline_never_replays_the_encoder(self):
        def fallback(*args, **kwargs):
            self.asr.calls += 1
            return self.resolve(*args, **kwargs)

        self.asr.recognition.side_effect = fallback
        self.drain.return_value["status"] = "empty"
        row = self.finish()
        self.assertTrue(row["fallback"])
        self.assertIsNone(row["ready"])
        self.model.source.take.assert_not_called()
        self.model.assert_not_called()

    def test_04_replay_and_native_exceptions_stop(self):
        self.model.source.take.return_value = ("second", "replay")
        with self.assertRaises(Refused):
            self.finish()
        self.model.assert_not_called()
        self.capture._turn = self.handle
        self.drain.return_value["error"] = "unexpected"
        with self.assertRaises(Refused):
            self.finish()

    def test_05_abstention_reasons_without_reading_content(self):
        self.assertEqual(paced.skipped(self.trace, "abstain"), "no_automatic_update")
        self.trace.update(16000, ("hello",), False)
        self.trace.update(32000, ("",), False)
        self.trace.update(34496, ("hello",), True)
        self.assertEqual(paced.skipped(self.trace, "abstain"), "blank_latest")
        self.trace.future = object()
        self.assertEqual(paced.skipped(self.trace, "abstain"), "invalid_partial_input")
        self.assertIsNone(paced.skipped(self.trace, "fallback"))

    def test_06_authority_does_not_depend_on_pending_candidate(self):
        for revoke in (True, False):
            with self.subTest(revoke=revoke), ThreadPoolExecutor(max_workers=1) as pool:
                synthetic = fixture.CaptureTests()
                synthetic.setUp()
                began, release = Event(), Event()
                trace = synthetic.ctx

                def project(request, wave, ticks):
                    began.set()
                    self.assertTrue(release.wait(1))
                    return fixture.emitted(request, wave, ticks)

                trace.pool, trace.project = pool, project
                listening = synthetic.attach(trace)
                self.capture._turn = trace.handle
                self.wave = trace.wave
                self.trace = trace

                def recognition(*args, **kwargs):
                    self.assertEqual(listening.finish_text(), "one two")
                    self.assertTrue(began.wait(1))
                    self.assertFalse(trace.future.done())
                    if revoke:
                        trace.revoke()
                    listening.cancel()
                    synthetic.now = 3020
                    release.set()
                    trace.future.result(timeout=1)
                    synthetic.now = 3120
                    return self.resolve(*args, **kwargs)

                self.asr.recognition.side_effect = recognition
                self.model.reset_mock()
                result = self.finish()
                self.assertEqual(result["reason"], "revoked" if revoke else "match")
                self.assertEqual(result["updates"], [1, 1])
                self.assertEqual(result["candidate"], 3020)
                self.assertEqual(result["asr"], 3120)
                self.assertEqual(synthetic.raw.call_count, 2)
                self.model.source.take.assert_called_once()
                self.model.assert_called_once()
                self.assertIsNone(trace.observer.request)

    def test_07_unauthorized_extra_decode_stops(self):
        def duplicate(*args, **kwargs):
            self.asr.calls += 2
            return self.resolve(*args, **kwargs)

        self.asr.recognition.side_effect = duplicate
        with self.assertRaises(Refused):
            self.finish()
