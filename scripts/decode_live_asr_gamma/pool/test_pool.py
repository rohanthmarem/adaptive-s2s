from __future__ import annotations

import copy
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

from ..cadence_paired.test_paired import observations
from ..cadence_paired_exploratory import verify_boundaries
from ..prefix.analysis import identical
from . import analysis, instrument, plan, run, telemetry

COUNT = 12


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
        with patch.object(plan.previous.limits, "GUARD", plan.GUARD):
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
        stages.values[1].peak_wall = 2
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

    def test_scheduled_controls(self):
        with run.configured():
            self.assertEqual(run.runner.schedule("build"), [(-1, "compile")])
            expected = [(-1, "wheel"), (0, "native"), (-1, "shared"), (1, "native")]
            self.assertEqual(run.runner.schedule("pilot"), expected)
            self.assertEqual(run.runner.record("build"), plan.ROOT / "build.json")
            self.assertTrue(run.runner.work("build").is_relative_to(plan.OUT))
            self.assertIs(run.scoring.comparison, analysis.comparison)
            self.assertIs(run.pilot.replay.observe, run.pilot.observe)
            self.assertIsNot(run.pilot.REPLAY, run.pilot.observe)
            self.assertIs(run.offline.run, run.build.run)
            self.assertEqual(run.pilot.replay.API, plan.API)
            self.assertEqual(run.pilot.replay.PINNED, plan.SPEC["sources"])
            self.assertEqual(plan.previous.PLAN.as_posix(), plan.SPEC["inherit"]["sources"])
        with patch.dict(plan.os.environ, {plan.SETTING: "shared"}), self.assertRaises(SystemExit):
            with run.configured():
                self.fail()

    def test_synthetic_replay(self):
        refs, samples = observations()
        rows = [row for b in samples if b["arm"] == "stock" for row in b["primary"]]
        batches, logs = [], []
        with run.configured(), patch.dict(
            analysis.DESIGN, expected_endpoints=36, expected_abandoned=0, expected_updates=36
        ):
            for block, arm in run.runner.schedule("pilot"):
                primary = copy.deepcopy([r for r in rows if block == -1 or r["block"] == block])
                for row in primary:
                    turn = row["endpoints"][0]
                    meter = telemetry.Totals()
                    for value in meter.values:
                        value.calls = 1
                        value.wall = value.peak_wall = 1000
                    update = {
                        "stopping": True, "samples": row["samples"], "output": "", "lines": 1, "updated": 1,
                        "events": meter.export() if arm != "wheel" else [],
                    }
                    turn.update(complete_trace=True, updates=[update], capture_first=0)
                    if arm == "shared":
                        turn["ms"].update(endpoint=79, recognition=77.5)
                startup = {"threads": 10 if arm == "shared" else 26}
                batches.append({"block": block, "arm": arm, "primary": primary, "startup": startup})
                logs.append({"block": block, "arm": arm, "cpu_s": 2 if block < 0 else 1, "wall_s": 160})
            result = analysis.comparison("pilot", refs, batches, logs)
            self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))
            self.assertTrue(result["criteria_met"], result["checks"])
            self.assertEqual(result["stage_by_update"]["shared"]["stop"]["stages"]["encoder"]["calls"], 36)
            changed = batches[2]["primary"][0]["endpoints"][0]["updates"][0]
            changed["events"][0]["encoder"]["calls"] = 2
            self.assertFalse(analysis.comparison("pilot", refs, batches, logs)["criteria_met"])
            changed["events"][0]["encoder"]["calls"] = 1
            changed["output"] = "late"
            self.assertFalse(analysis.comparison("pilot", refs, batches, logs)["criteria_met"])
            with self.assertRaises(ValueError):
                analysis.comparison("pilot", refs, batches[::-1], logs)

    def retirement(self, supersede):
        import numpy as np
        from inkling_duplex.streaming_asr import StreamingAdapter

        entered, released = Event(), Event()
        actions = []

        def flush():
            entered.set()
            if not released.wait(3):
                raise RuntimeError("Blocked synthetic flush")
            return "stale"

        backend = SimpleNamespace(
            push=lambda samples: actions.append(len(samples)), finish_text=flush,
            finish=lambda: actions.append("late"), cancel=lambda: actions.append("release"),
        )
        adapter = StreamingAdapter(SimpleNamespace(begin=lambda: backend, close=lambda: None), timeout_s=4)
        samples = np.zeros(512, dtype=np.float32)
        try:
            turn = adapter.begin(0)
            self.assertTrue(turn.push(0, samples))
            with ThreadPoolExecutor(max_workers=1) as callers:
                pending = callers.submit(turn.stop, len(samples), samples)
                try:
                    self.assertTrue(entered.wait(2))
                    if supersede:
                        adapter.begin(512).cancel()
                    else:
                        turn.cancel()
                    self.assertIsNone(pending.result(timeout=1))
                    self.assertFalse(turn.push(512, samples))
                    self.assertTrue(turn.metrics()["draining"])
                finally:
                    released.set()
        finally:
            released.set()
            adapter.close()
        self.assertFalse(turn.metrics()["draining"])
        self.assertEqual(turn.metrics()["status"], "superseded" if supersede else "cancelled")
        self.assertEqual(actions, [512, "release"])

    def test_interrupt_during_flush(self):
        self.retirement(False)

    def test_supersede_during_flush(self):
        self.retirement(True)
