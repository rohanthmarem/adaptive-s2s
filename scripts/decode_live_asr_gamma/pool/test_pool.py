from __future__ import annotations

import copy
import unittest
from datetime import datetime
from unittest.mock import patch

from ..cadence_paired_exploratory import verify_boundaries
from ..prefix.analysis import identical
from . import analysis, instrument, plan, telemetry


class Protocol(unittest.TestCase):
    def test_slots(self):
        with patch.dict(plan.os.environ):
            for stage, bounds in plan.SPEC["authority_utc"].items():
                left, right = map(datetime.fromisoformat, bounds)
                self.assertEqual(plan.slot(stage, left), bounds)
                with self.assertRaises(SystemExit):
                    plan.slot(stage, right)
            with self.assertRaises(ValueError):
                plan.slot("paired")

    def test_resource_boundaries(self):
        verify_boundaries()

    def test_changed_width(self):
        for arm, threads in (("native", 26), ("wheel", 26), ("shared", 10)):
            telemetry.verify_start(arm, threads)
            with self.assertRaises(ValueError):
                telemetry.verify_start(arm, threads + 1)

    def test_invalid_config(self):
        with self.assertRaises(ValueError):
            instrument.rewrite("")

    def test_stage_counters(self):
        stages = telemetry.Totals()
        self.assertFalse(stages.export())
        stages.values[1].calls = 1
        with self.assertRaises(ValueError):
            stages.export()
        stages.values[1].wall = 2
        self.assertEqual(stages.export()[0]["encoder"]["calls"], 1)
        stages.values[1].failures = 1
        with self.assertRaises(ValueError):
            stages.export()

    def test_gates(self):
        left = {
            "ms": {"endpoint": {"p95": 200, "p50": 100}, "cpu": {"total": 500}},
            "overruns": {"arrival": 3, "callback": 0, "blocking": 6},
            "peak_pending_samples": {"max": 512},
        }
        good = copy.deepcopy(left)
        good["ms"]["endpoint"]["p95"] = 160
        self.assertTrue(all(analysis.gates(left, good, 500, 500).values()))
        for field, key in (("endpoint", "p95"), ("endpoint", "p50"), ("cpu", "total")):
            bad = copy.deepcopy(good)
            bad["ms"][field][key] += 0.001
            self.assertFalse(all(analysis.gates(left, bad, 500, 500).values()))
        self.assertFalse(all(analysis.gates(left, good, 500, 501).values()))
        for field in ("peak_pending_samples", "overruns"):
            for key in good[field]:
                bad = copy.deepcopy(good)
                bad[field][key] += 1
                self.assertFalse(all(analysis.gates(left, bad, 500, 500).values()))

    def test_abandoned_trace(self):
        row = dict.fromkeys((
            "id", "silero", "calls", "cache", "counts", "positions", "text_sha256", "timing_sha256", "unfinished",
        ), 0)
        row["endpoints"] = []
        row["abandoned"] = [{
            "trace": {"status": "cancelled", "received": 2048, "consumed": 512, "draining": False},
            "updates": [{"stopping": False, "samples": 512, "output": "partial", "lines": 1, "updated": 1}],
            "complete_trace": True,
        }]
        self.assertTrue(identical([row], [copy.deepcopy(row)]))
        for field, value in (("consumed", 2048), ("status", "ok"), ("draining", True)):
            bad = copy.deepcopy(row)
            bad["abandoned"][0]["trace"][field] = value
            self.assertFalse(identical([row], [bad]))
        for field, value in (("stopping", True), ("output", "stale"), ("samples", 2048)):
            bad = copy.deepcopy(row)
            bad["abandoned"][0]["updates"][0][field] = value
            self.assertFalse(identical([row], [bad]))

    def test_missing_phase(self):
        sample = {"stopping": True, "events": []}
        changed = {"stopping": True, "events": [{"encoder": {"calls": 1}}]}
        self.assertNotEqual(analysis.signature(sample), analysis.signature(changed))
        self.assertNotEqual(analysis.signature(sample), analysis.signature(sample | {"stopping": False}))
