from __future__ import annotations

import hashlib
import unittest
from array import array
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock

from scripts import decode_d18_capture as capture
from scripts import decode_d18_shadow_contract as contract


def emitted(request, wave, stream):
    return contract.Projection.bind(request, {key: contract.digest(key) for key in contract.FIELDS})


class Deferred:
    def __init__(self):
        self.action = None
        self.flushed = False

    def submit(self, function, *args):
        if self.action is not None:
            raise AssertionError("duplicate dispatch")
        self.action = lambda: function(*args)
        return self

    def result(self, timeout):
        if not self.flushed:
            raise AssertionError("blocking the native flush")
        return self.action()


class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.pool = Deferred()
        self.wave = array("f", [0.25] * 34496)
        self.state = SimpleNamespace(_active=object(), _lock=Lock())
        self.native = SimpleNamespace(update_transcription=Mock())
        self.native.update_transcription.return_value = SimpleNamespace(lines=[SimpleNamespace(text="one two")])
        self.native_turn = SimpleNamespace(samples=32768, decoder=SimpleNamespace(_stream=self.native))
        self.listening = SimpleNamespace(
            turn=self.native_turn, stream=SimpleNamespace(samples=33280), digest=hashlib.sha256(self.wave),
            marker=self.state._active, source=self.state, size=len(self.wave), tail=self.wave[-1216:],
            push=Mock(), finish_text=Mock(side_effect=self.flush), finish=Mock(), cancel=Mock(),
        )
        self.project = Mock(side_effect=emitted)
        self.now = 3010
        self.ctx = self.record(True)

    def record(self, tap):
        return capture.Trace("window", 1, 13632, tap, self.project, self.pool, lambda: self.now)

    def flush(self):
        self.pool.flushed = True
        self.native.update_transcription()
        return "one two"

    def attach(self, ctx, partial=True):
        self.raw = self.native.update_transcription
        wrapped = ctx.listen(self.listening)
        if partial:
            self.native.update_transcription()
        handle = SimpleNamespace(metrics=lambda: {"received": 34496, "consumed": 34496, "status": "stopping"})
        handle._owner = SimpleNamespace(_active=handle)
        handle._changed = Lock()
        handle._start = 13632
        self.native_turn.samples = 34496
        ctx.endpoint(handle, self.wave, 48128, 38400, 3008)
        return wrapped

    def test_00_stock_tracks_natural_updates_without_submitting(self):
        stock = self.record(False)
        wrapped = self.attach(stock)
        self.assertEqual(wrapped.finish_text(), "one two")
        self.assertEqual(self.raw.call_count, 2)
        self.assertIsNone(self.pool.action)
        self.assertIsNone(stock.observer)
        self.assertEqual(stock.update_counts(), [1, 1])
        wrapped.cancel()
        self.listening.cancel.assert_called_once()
        self.assertIs(self.native.update_transcription, self.raw)

    def test_01_sealed_submission_never_waits_for_projection(self):
        wrapped = self.attach(self.ctx)
        self.assertEqual(wrapped.finish_text(), "one two")
        self.assertIsNotNone(self.pool.action)
        self.assertEqual(self.raw.call_count, 2)
        self.project.assert_not_called()
        self.assertEqual(self.ctx.update_counts(), [1, 1])
        request = self.ctx.observer.request
        self.assertEqual(request.transcript, "one two")
        self.now = 3020
        result = self.ctx.settle(emitted(request, None, None), 3120, fallback=False)
        self.assertEqual(result.reason, "match")
        self.assertEqual(result.raw_ms, 100)
        self.assertEqual(result.upper_ms, 110)
        self.assertEqual(self.ctx.observer.submissions, 1)
        self.assertIsNone(self.ctx.observer.request)

    def test_02_no_partial_or_stopping_only_abstains(self):
        wrapped = self.attach(self.ctx, partial=False)
        wrapped.finish_text()
        self.assertEqual(self.ctx.update_counts(), [0, 1])
        self.assertIsNone(self.pool.action)
        self.assertEqual(self.ctx.settle(None, 3120, fallback=False).reason, "abstain")

    def test_03_latest_empty_update_wins(self):
        wrapped = self.attach(self.ctx)
        self.raw.return_value = SimpleNamespace(lines=[])
        self.native.update_transcription()
        wrapped.finish_text()
        self.assertIsNone(self.pool.action)
        self.assertEqual(self.ctx.update_counts(), [2, 1])

    def test_04_replaced_marker_and_tail_never_submit(self):
        wrapped = self.attach(self.ctx)
        self.state._active = object()
        wrapped.finish_text()
        self.assertIsNone(self.pool.action)

    def test_05_different_tail_never_submits(self):
        wrapped = self.attach(self.ctx)
        self.listening.tail[-1] = -0.25
        wrapped.finish_text()
        self.assertIsNone(self.pool.action)

    def test_06_fallback_receives_no_credit(self):
        wrapped = self.attach(self.ctx)
        wrapped.finish_text()
        self.now = 3020
        request = self.ctx.observer.request
        result = self.ctx.settle(emitted(request, None, None), 3120, fallback=True)
        self.assertEqual(result, contract.Credit("fallback"))

    def test_07_native_failure_propagates(self):
        self.native.update_transcription.side_effect = RuntimeError("native")
        wrapped = self.attach(self.ctx, partial=False)
        with self.assertRaises(RuntimeError):
            wrapped.finish_text()
        wrapped.cancel()
        self.assertIs(self.native.update_transcription, self.raw)

    def test_08_pending_last_frame_does_not_dispatch(self):
        wrapped = self.attach(self.ctx)
        self.ctx.handle.metrics = lambda: {"received": 34496, "consumed": 33984, "status": "stopping"}
        wrapped.finish_text()
        self.assertIsNone(self.pool.action)

    def test_09_deactivated_turn_is_not_current(self):
        wrapped = self.attach(self.ctx)
        self.ctx.handle._owner._active = object()
        wrapped.finish_text()
        self.assertIsNone(self.pool.action)

    def test_10_wrong_capture_start(self):
        wrapped = self.attach(self.ctx)
        self.ctx.handle._start += 1
        wrapped.finish_text()
        self.assertIsNone(self.pool.action)

    def test_11_cancel_at_readiness_has_zero_credit(self):
        wrapped = self.attach(self.ctx)
        wrapped.finish_text()
        reference = emitted(self.ctx.observer.request, None, None)
        self.now = 3020
        self.ctx.revoke()
        self.assertEqual(self.ctx.settle(reference, 3120, fallback=False), contract.Credit("revoked"))
