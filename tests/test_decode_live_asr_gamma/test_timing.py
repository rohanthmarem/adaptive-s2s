from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from decode_live_asr_gamma import pipeline, timing

from inkling_duplex.speech import RecognizedSpeech


class MeasuredTime:
    def __init__(self):
        self.wall = self.cpu = 0

    def work(self, millis):
        self.wall += millis * 1_000_000
        self.cpu += millis * 1_000_000

    def wait(self, seconds):
        self.wall += round(seconds * 1e9)


class TimingTests(unittest.TestCase):
    def trace(self, service, *, paced, change=False):
        clock = MeasuredTime()
        delays = iter(service)
        frame = MagicMock()
        frame.native_intervals = 15
        model = MagicMock(spec=pipeline.StreamingASR)
        model.begin.side_effect = lambda: (clock.work(4), frame)[1]
        frame.push.side_effect = lambda x: clock.work(next(delays))
        frame.finish_text.side_effect = lambda: (clock.work(25), "ready")[1]
        final = pipeline.Final(RecognizedSpeech("changed" if change else "ready", ()), "text_only")
        frame.finish.side_effect = lambda: (clock.work(15), final)[1]
        frame.cancel.side_effect = lambda: clock.work(2)
        with (
            patch.object(timing, "perf_counter_ns", side_effect=lambda: clock.wall),
            patch.object(timing, "process_time_ns", side_effect=lambda: clock.cpu),
            patch.object(timing, "Event", return_value=clock),
        ):
            return timing.measure(model, np.zeros(512 * len(service), dtype=np.float32), paced=paced)

    def test_both_clocks_match_when_final_block_pays_old_work(self):
        for paced in (False, True):
            _, totals, details = self.trace([45, 28, 47], paced=paced)
            self.assertEqual(totals["tail"], 56)
            self.assertEqual(totals["ready"], 98)
            self.assertEqual(details["text_ready"], 81)
            self.assertEqual(details["alignment"], 17)
            self.assertEqual(details["service"], 166)
            self.assertEqual(details["slow_frames"], 2)
            self.assertEqual(details["frames"], 3)
            self.assertEqual(details["slowest_push"], 47)
            self.assertEqual(details["native_intervals"], 15)
            self.assertEqual(totals["cpu"], 166)
            self.assertEqual(totals["wall"], 194 if paced else 166)

    def test_late_quiet_period_can_pay_off_backlog(self):
        _, totals, details = self.trace([55, 2, 4], paced=True)
        self.assertEqual(totals["max_backlog"], 55)
        self.assertEqual(totals["tail"], 4)
        self.assertEqual(totals["ready"], 46)
        self.assertEqual(details["text_ready"], 29)

    def test_no_later_revision(self):
        with self.assertRaisesRegex(ValueError, "earlier transcript"):
            self.trace([1], paced=False, change=True)
