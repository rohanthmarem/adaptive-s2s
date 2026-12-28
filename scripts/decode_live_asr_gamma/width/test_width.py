from __future__ import annotations

import copy
import json
import os
import unittest
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import patch

from ..cadence_paired.test_paired import observations
from ..cadence_paired_exploratory import verify_boundaries
from . import analysis, instrument, plan, run, telemetry, timing

COUNT = 13


def stamp(arm):
    n = 4 if arm == "zero" else 7
    return {
        "mode": 0 if arm == "zero" else 8, "clock": [1, 2, 3],
        "pools": {name: dict(zip(telemetry.FIELDS, [1, n, n, n, 0, 0], strict=True)) for name in plan.TARGETS},
    }


def synthetic(rows, stage):
    batches, logs = [], []
    for block, arm in plan.schedule(stage):
        primary = copy.deepcopy(plan.ordered(rows, block))
        for row in primary:
            t = row["endpoints"][0]
            n = row["samples"]
            delay = 76 if arm == "eight" else 100
            due = 1000 + n * 62500
            entry = due + 1500000
            returned = due + delay * 10**6
            t["ms"].update(endpoint=delay, recognition=delay - 1.5, drain=1.0)
            t["clock_ns"] = [1000, due, due + 500000, entry, returned, returned + 10**6]
            t["submissions"] = [[0, n, 1000, 2000, True]]
            t["operations"] = [
                ["push", entry - 1000, entry + 10**6, 1, 2, n],
                ["flush", entry + 10**6, returned, 3, 4, 0],
            ]
            start = entry + 10**6
            events = [[i, start + 2 * i, start + 2 * i + 1, i, i + 1, 0] for i in range(5)]
            update = {
                "stopping": True, "samples": n, "output": "ok", "lines": 1, "updated": 1,
                "events": [] if arm == "wheel" else events, "ns": [start, returned, 0, 9],
            }
            t.update(complete_trace=True, updates=[update], capture_first=0)
        batches.append({"block": block, "arm": arm, "primary": primary})
        logs.append({"block": block, "arm": arm, "cpu_s": 5, "wall_s": 160})
    return batches, logs


class Tests(unittest.TestCase):
    def test_guard(self):
        with patch.object(plan.limits, "GUARD", plan.GUARD):
            verify_boundaries()

    def test_slots(self):
        with patch.dict(os.environ):
            for stage, times in plan.SPEC["authority_utc"].items():
                a, b = map(datetime.fromisoformat, times)
                self.assertEqual(plan.slot(stage, a), times)
                with self.assertRaises(SystemExit):
                    plan.slot(stage, b)
            with self.assertRaises(ValueError):
                plan.slot("pilot")

    def test_order(self):
        with run.configured():
            self.assertEqual(run.runner.schedule("first"), [(-1, k) for k in ("zero", "wheel", "eight")])
            self.assertEqual(run.runner.schedule("second"), [(-2, k) for k in ("eight", "wheel", "zero")])
            self.assertIs(run.scoring.comparison, analysis.comparison)
            self.assertIs(run.offline.run, run.build.run)
            self.assertIs(run.pilot.replay.observe, run.pilot.observe)
            self.assertEqual(run.runner.record("second"), plan.ROOT / "second.json")
            self.assertEqual(run.pilot.replay.API, plan.API)
            self.assertEqual(plan.SPEC["sources"], run.pilot.replay.PINNED)
            self.assertIsNone(run.runner.dependency("build"))
        with self.assertRaises(ValueError):
            plan.ordered([], 1)

    def test_unexpected_environment(self):
        with patch.dict(os.environ, {plan.SETTING: "zero"}), self.assertRaises(SystemExit):
            with run.configured():
                self.fail()

    def test_direct_counts(self):
        for arm in ("zero", "eight"):
            telemetry.validate_snapshot(arm, stamp(arm))
            for name in plan.TARGETS:
                for field in telemetry.FIELDS:
                    data = stamp(arm)
                    data["pools"][name][field] += 1
                    with self.assertRaises(ValueError):
                        telemetry.validate_snapshot(arm, data)
        with self.assertRaises(ValueError):
            telemetry.validate_snapshot("wheel", stamp("zero"))
        with self.assertRaises(ValueError):
            telemetry.validate_snapshot("eight", stamp("zero"))

    def test_clocks_and_mode(self):
        bad = stamp("zero") | {"clock": [7, 9, 8]}
        with self.assertRaises(ValueError):
            telemetry.validate_snapshot("zero", bad)
        event = [2, 11, 18, 50, 53, 0]
        update = {"ns": [10, 20, 1, 5], "events": [event]}
        telemetry.validate_update(update, "zero")
        with self.assertRaises(ValueError):
            telemetry.validate_update(update, "wheel")
        for index, v in ((0, 5), (1, 8), (2, 21), (3, 54), (5, 1)):
            invalid = copy.deepcopy(update)
            invalid["events"][0][index] = v
            with self.assertRaises(ValueError):
                telemetry.validate_update(invalid, "zero")

    def test_unchanged_dispatch(self):
        turn = SimpleNamespace()
        calls = []

        def invoke(t, key, fn, block):
            calls.append((t is turn, key, len(block)))
            return fn(block)

        result = telemetry.timed(invoke)(turn, "push", sum, [1, 7])
        self.assertEqual(result, 8)
        self.assertEqual(calls, [(True, "push", 2)])
        self.assertEqual(turn._observed_operations[0][-1], 2)
        submit = telemetry.submitted(lambda t, first, block: False)
        self.assertFalse(submit(turn, 4, [0]))
        self.assertFalse(turn._observed_submissions[0][-1])

    def test_source_boundaries(self):
        with self.assertRaises(ValueError):
            instrument.rewrite("")
        worker = plan.CODE.parent / "cadence" / "worker.py"
        source = worker.read_text()
        changed = instrument.timeline(source)
        compile(changed, str(worker), "exec", dont_inherit=True)
        self.assertEqual(len(changed.splitlines()), len(source.splitlines()) + 1)
        with self.assertRaises(ValueError):
            instrument.timeline(changed + source)

    def test_no_outcome_branch(self):
        refs, prior = observations()
        rows = [r for b in prior if b["arm"] == "stock" for r in b["primary"]]
        first = synthetic(rows, "first")
        first[1][0]["cpu_s"] = 0.1
        self.assertEqual(analysis.comparison("first", refs, *first), {
            "retained_windows": [36, 36, 36], "decision": None,
        })
        with self.assertRaises(ValueError):
            analysis.comparison("first", refs, first[0][::-1], first[1])

    def test_gate_thresholds(self):
        reference = {
            "ms": {"endpoint": {"p50": 50, "p95": 100}, "cpu": {"total": 10}},
            "overruns": {"arrival": 1, "blocking": 1, "callback": 0}, "peak_pending_samples": {"max": 512},
        }
        candidate = copy.deepcopy(reference)
        candidate["ms"]["endpoint"]["p95"] = 80
        self.assertTrue(all(analysis.gates(reference, candidate, 10, 10).values()))
        for part, field in (("endpoint", "p50"), ("endpoint", "p95"), ("cpu", "total")):
            bad = copy.deepcopy(candidate)
            bad["ms"][part][field] += 0.01
            self.assertFalse(all(analysis.gates(reference, bad, 10, 10).values()))
        self.assertFalse(all(analysis.gates(reference, candidate, 10, 10.01).values()))
        for key in candidate["overruns"]:
            bad = copy.deepcopy(candidate)
            bad["overruns"][key] += 1
            self.assertFalse(all(analysis.gates(reference, bad, 10, 10).values()))

    def test_pending(self):
        _, prior = observations()
        turns = synthetic([prior[0]["primary"][0]], "first")[0][0]["primary"][0]["endpoints"]
        t = turns[0]
        p = timing.pending(t)
        self.assertEqual(p["pending_samples"], t["stop"])
        self.assertEqual(p["already_running_push_ms"], 1)
        self.assertEqual(p["queue_ms"], 0.5)
        self.assertEqual(p["before_flush_ms"], 1)
        t["clock_ns"][1] += 1
        with self.assertRaises(ValueError):
            timing.pending(t)

    def test_unsafe_synthetic(self):
        refs, prior = observations()
        rows = [r for b in prior if b["arm"] == "stock" for r in b["primary"]]
        first, second = (synthetic(rows, stage) for stage in ("first", "second"))
        with patch.dict(analysis.DESIGN, expected_endpoints=36, expected_updates=36, expected_abandoned=0):
            result = analysis.both(refs, first, second)
            self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
            self.assertTrue(result["criteria_met"], result["passes"]["first"]["checks"])
            self.assertFalse(result["promotion"])
            second[1][0]["cpu_s"] += 1
            self.assertFalse(analysis.both(refs, first, second)["criteria_met"])
            second[1][0]["cpu_s"] -= 1
            update = second[0][0]["primary"][0]["endpoints"][0]["updates"][0]
            update["output"] = "changed"
            self.assertFalse(analysis.both(refs, first, second)["criteria_met"])
            update["output"] = "ok"
            update["events"].pop()
            self.assertFalse(analysis.both(refs, first, second)["criteria_met"])

    def test_abandoned_late(self):
        refs, prior = observations()
        rows = [r for b in prior if b["arm"] == "stock" for r in b["primary"]]
        first, second = (synthetic(rows, stage) for stage in ("first", "second"))
        for batches in (first[0], second[0]):
            for batch in batches:
                row = next(r for r in batch["primary"] if r["id"] == refs[0]["id"])
                cancel = copy.deepcopy(row["endpoints"][0])
                cancel.update(final_updates=0, updates=[])
                cancel["trace"].update(status="cancelled", consumed=0)
                row["abandoned"] = [cancel]
        with patch.dict(analysis.DESIGN, expected_endpoints=36, expected_updates=36, expected_abandoned=1):
            self.assertTrue(analysis.both(refs, first, second)["criteria_met"])
            first[0][2]["primary"][0]["abandoned"][0]["trace"]["draining"] = True
            self.assertFalse(analysis.both(refs, first, second)["criteria_met"])
