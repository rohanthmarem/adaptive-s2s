from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from . import instrument
from .audit import gates, project, summarize
from .gate import FRAME, frontend_chunks
from .report import verify_counts

MS = 1_000_000


def capture(*, final_packets=2, cuts=1, partial_ms=100, closed=True):
    count = cuts * 32 + final_packets
    origin = 50 * 10**9
    completed = origin
    chunks = 0
    operations, submissions, frames, updates = [], [], [], []

    def update(sample, begin, duration, stopping):
        nonlocal chunks
        new = frontend_chunks(sample)
        stages = [0] * (new - chunks) + [1, 2, 3, 4]
        events = [[stage, begin + i, begin + i + 1, i * 10, i * 10 + 10, 0] for i, stage in enumerate(stages)]
        events[-1][2] = begin + duration - 1
        chunks = new
        updates.append({
            "samples": sample, "stopping": stopping,
            "ns": [begin, begin + duration, 0, len(events) * 10], "events": events,
        })
        return begin + duration + 1

    for n in range(1, count + 1):
        sample = n * FRAME
        quiet = max(0, n - count + (19 if closed else 18))
        due = origin + 32 * n * MS
        frames.append([sample, n - quiet, quiet, closed and n == count, due + 20, due + 30])
        submissions.append([sample - FRAME, FRAME, due + 50, due + 60, True])
        start = max(completed, due + 70)
        completed = update(sample, start + 10, partial_ms * MS, False) if n % 32 == 0 else start + 10
        operations.append(["push", start, completed, 0, 1, FRAME])
    if closed:
        returned = update(sample, completed + 10, MS, True)
        operations.append(["flush", completed, returned, 1, 2, 0])
    else:
        returned = completed
    return {
        "first": 0, "capture_first": 0, "stop": sample, "last_voice": sample - quiet * FRAME,
        "trace": {"received": sample, "consumed": sample},
        "partials": cuts, "complete_trace": True, "observations": frames,
        "submissions": submissions, "operations": operations, "updates": updates,
        "clock_ns": [origin, due, due + 10, due + 40, returned + 10, returned + 20],
    }


class CensusTest(unittest.TestCase):
    def test_no_frontend_or_final_credit_and_exact_thresholds(self):
        decision, = project(capture(), True)
        self.assertEqual((decision.action, decision.credit_ns, decision.frontend_ns), ("coalesce", 40, 120))
        counts = summarize([[decision]] * 5)
        self.assertEqual(counts["superseded_endpoints"], 5)
        self.assertTrue(all(gates(counts, 10_000).values()))
        self.assertFalse(gates(counts, 10_001)["minimum_worker_cpu"])
        self.assertFalse(gates(summarize([[decision]] * 4), 1_000)["minimum_endpoints"])
        with self.assertRaises(ValueError):
            gates(counts, 199)

    def test_on_time_delivery_is_a_veto_even_when_other_cuts_qualify(self):
        visible = project(capture(partial_ms=15), True)
        self.assertTrue(visible[0].merge)
        self.assertTrue(visible[0].lost)
        totals = summarize([visible] + [project(capture(), True)] * 5)
        self.assertEqual(totals["non_frontend_cpu_ns"], 200)
        self.assertEqual(totals["superseded_endpoints"], 5)
        self.assertFalse(gates(totals, 9_999)["preclose_coverage"])

    def test_native_return_straddling_close_is_ineligible(self):
        turn = capture()
        turn["updates"][0]["events"][-1][2] = turn["observations"][-1][-1]
        outcome, = project(turn, True)
        self.assertTrue(outcome.ambiguous)
        self.assertTrue(outcome.lost)
        self.assertEqual(outcome.credit_ns, 0)

    def test_no_chunk_no_credit_even_with_a_quiet_endpoint(self):
        totals = summarize([project(capture(cuts=5, final_packets=1), True)])
        self.assertEqual(totals["no_extra_chunk"], 1)
        self.assertEqual(totals["non_frontend_cpu_ns"], 0)
        self.assertEqual(totals["superseded_endpoints"], 0)
        (same_tick,) = project(capture(final_packets=0), True)
        self.assertEqual(same_tick.action, "closed")
        self.assertFalse(same_tick.merge)

    def test_abandoned_and_nonterminal_partials_stay_in_the_denominator(self):
        pending = project(capture(final_packets=0, closed=False), False)
        self.assertEqual(pending[0].action, "expired")
        stats = summarize([pending, project(capture(final_packets=5), True)])
        self.assertEqual(stats["partials"], 2)
        self.assertEqual(stats["actions"], {"expired": 1, "immediate": 1})
        self.assertEqual(stats["superseded_endpoints"], 0)

    def test_single_voiced_frame_can_reach_the_fixed_deadline_before_any_cut(self):
        short = project(capture(cuts=0, final_packets=20), True)
        totals = summarize([short])
        self.assertEqual((totals["captures"], totals["partials"], totals["non_frontend_cpu_ns"]), (1, 0, 0))

    def test_inconsistent_ledger_fails_closed(self):
        changes = [
            lambda t: t["observations"].pop(2),
            lambda t: t["submissions"][1].__setitem__(0, 0),
            lambda t: t["updates"][0].__setitem__("samples", 16000),
            lambda t: t["updates"][-1]["events"].pop(0),
            lambda t: t["updates"][-1]["events"].pop(1),
            lambda t: t["updates"][0]["events"][0].__setitem__(4, 10**12),
            lambda t: t["updates"][0]["ns"].__setitem__(0, 0),
            lambda t: t["operations"].pop(0),
            lambda t: t.__setitem__("complete_trace", False),
        ]
        for change in changes:
            with self.subTest(change=change):
                turn = capture()
                change(turn)
                with self.assertRaises(ValueError):
                    project(turn, True)

    def test_vad_publication_and_stock_receipt_are_both_preserved(self):
        class Base:
            first = 192

            def publish(self, stop, taker, t):
                self.quiet = int(t)

            def receipt(self, audio, trace):
                return {"trace": trace}

        record = instrument.instrument(Base)()
        taker = SimpleNamespace(voiced=0.128, turn_open=False)
        with patch.object(instrument, "perf_counter_ns", side_effect=[100, 110]):
            record.publish(1024, taker, 19)
        self.assertEqual(record.receipt(None, 5), {
            "observations": [[832, 4, 19, True, 100, 110]], "trace": 5,
        })

    def test_graph_and_edit_counts_are_independent(self):
        expected = {
            "windows": 1, "meetings": 1, "speakers": 1, "words": 2, "callbacks": 34, "rate": 16000,
            "endpoints": 1, "windows_with_endpoint": 1, "abandoned": 0, "partials": 1,
            "abandoned_partials": 0, "stops": 1, "substitutions": 1, "insertions": 0,
            "deletions": 0, "trailing_missing": 0,
        }
        scope = {"expected": expected, "graphs": {"frontend": [12, 1]}}
        summary = {
            "windows": 1, "endpoint_windows": 1, "frames": 34, "endpoints": 1, "abandoned": 0,
            "abandoned_partials": 0, "counts": expected | {"ref": 2},
        }
        timeline = {
            phase: {"updates": 1, "graph_ms_per_update": {"frontend": {"calls": n}}}
            for phase, n in (("partial", 12), ("stop", 1))
        }
        refs = [{"meeting": "m", "speaker": "s"}]
        self.assertTrue(all(verify_counts(scope, summary, timeline, refs).values()))
        summary["counts"]["deletions"] = 1
        scope["graphs"]["frontend"][1] = 0
        self.assertFalse(any(verify_counts(scope, summary, timeline, refs).values()))
