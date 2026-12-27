import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

from reasoning_gap_data import CLOCK
from reasoning_gap_external_metric import Reference, Span, observe
from reasoning_gap_rearm import WATCH, simulate
from reasoning_gap_recovery import timeline
from reasoning_gap_trigger import track


def replay(signal):
    events = track(signal)[0]
    schedules = {k: {e.stop: 31 for e in events} for k in (18, 19)}
    return {"controllers": simulate(signal, schedules)}


class OrphanChronology(unittest.TestCase):
    def test_new_voice_precedes_later_endpoint(self):
        p = [1] * 5 + [0] * 7 + [1] * 2 + [0] * (WATCH + 2) + [1] * 5 + [0] * 35
        row = timeline(p, replay(p), 14, 14 + WATCH)
        self.assertEqual(row["late_fragment_voiced_packets"], 2)
        self.assertEqual(row["next_active_ms"], 96)
        self.assertEqual(row["next_qualified_ms"], (2 + 5 + 7) * 32)
        self.assertFalse(row["fresh"]["same_offset"])
        self.assertEqual(row["fresh"]["newly_qualified_before_release"], 1)
        self.assertEqual(row["fresh"]["after_old_ms"], (2 + 5 + 31) * 32)

    def test_bounded_release_after_eof_requires_padding(self):
        p = [1] * 5 + [0] * 7 + [1] + [0] * 250
        record = replay(p)
        t = timeline(p, record, 13, 13 + WATCH)
        self.assertIsNone(t["fresh"])
        self.assertIsNone(t["next_active_ms"])
        self.assertTrue(t["bounded"]["same_offset"])
        self.assertEqual(t["bounded"]["after_old_ms"], 1600)
        end = 120 * CLOCK
        ref = Reference("livekit", "synthetic", end, (), Span(13 * CLOCK, end))
        times = [
            v * CLOCK for _, v in record["controllers"]["gamma18_bounded"]["endpoints"]
        ]
        self.assertIsNone(observe(ref, times, [], False).delay)
        self.assertEqual(observe(ref, times, [], True).delay, 4_640_000)

    def test_short_group_can_span_brief_silence(self):
        p = [1] * 6 + [0] * 10 + [1, 0, 0, 1, 1] + [0] * 140
        row = timeline(p, replay(p), 21, 21 + WATCH)
        self.assertEqual(row["late_fragment_voiced_packets"], 3)
        self.assertEqual(row["previous_eligible_stop"], 6)
        self.assertIsNone(row["next_qualified_ms"])

    def test_non_watchdog_release_is_not_an_orphan(self):
        p = [1] * 4 + [0] * 100
        with self.assertRaisesRegex(ValueError, "Not an orphan"):
            timeline(p, replay(p), 4, 35)


if __name__ == "__main__":
    unittest.main()
