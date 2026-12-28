from __future__ import annotations

import copy
import ctypes
import json
import os
import unittest
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import patch

from ..cadence_paired_exploratory import verify_boundaries
from ..cadence_paired.test_paired import observations
from . import analysis, instrument, plan, run, telemetry


def capture(text="abc"):
    return {
        "trace": {"status": "ok", "draining": False, "consumed": 4, "received": 4},
        "complete_trace": True, "ms": {"endpoint": 80.0},
        "updates": [{"stopping": False, "samples": 4, "output": text, "lines": 1, "updated": 1, "events": []}],
    }


def event():
    e = telemetry.Row()
    e.epoch = 2
    e.reset = e.invalidated = e.decoded = e.full = e.identified = e.compared = 1
    e.token_count = e.frames = e.emitted = 3
    e.draft = 4
    e.accepted = e.first = 2
    e.replayed = 3
    e.count = 2
    e.bits[0] = 12
    e.key_exact = e.value_exact = e.prediction_exact = e.logits_exact = 1
    e.verification.wall = 5_000_000
    e.decode.wall = 40_000_000
    e.decode.cpu = 30_000_000
    e.replay.wall = 22_000_000
    e.replay.cpu = 12_000_000
    return e.export()


def sample():
    row = dict.fromkeys((
        "id", "silero", "calls", "cache", "counts", "positions", "text_sha256", "timing_sha256", "unfinished",
    ), 0)
    turn = capture()
    turn["updates"][0]["events"] = [event()]
    return [row | {"endpoints": [turn], "abandoned": []}]


def probe(rows):
    return analysis.trace(rows, {"cpu": 100, "wall": 200}, "shadow")


class PrefixChecks(unittest.TestCase):
    def test_launch_guards(self):
        with patch.object(plan.limits, "GUARD", plan.GUARD):
            verify_boundaries()

    def test_slot(self):
        bounds = plan.SPEC["tests_build"]["approved_utc"]
        start, stop = map(datetime.fromisoformat, bounds)
        with patch.dict(os.environ):
            self.assertEqual(plan.slot("build", start), bounds)
            for now in (start - timedelta(microseconds=1), stop):
                with self.assertRaises(SystemExit):
                    plan.slot("build", now)

    def test_unapproved_slot(self):
        with patch.object(plan.source, "read", return_value={"stage": "pilot", "protocol": "different"}):
            with self.assertRaises(SystemExit):
                plan.slot("pilot")

    def test_anchor_rejects_ambiguity(self):
        for text in ("none", "xx"):
            with self.assertRaises(ValueError):
                instrument.one(text, "x", "y")

    def test_layout(self):
        self.assertEqual(ctypes.sizeof(telemetry.Row), 8632)
        self.assertEqual(event()["mismatches"], [2, 3])
        row = telemetry.Row()
        row.draft, row.count, row.bits[1] = 67, 1, 2
        row.first = row.accepted = 65
        self.assertEqual(row.export()["mismatches"], [65])
        row.bits[1] = 8
        with self.assertRaises(ValueError):
            row.export()

    def test_missed_measurement(self):
        a = sample()
        b = copy.deepcopy(a)
        b[0]["endpoints"][0]["complete_trace"] = False
        self.assertFalse(analysis.identical(a, b))

    def test_native_tokens_and_partials(self):
        a = sample()
        b = copy.deepcopy(a)
        self.assertTrue(analysis.identical(a, b, native=True))
        update = b[0]["endpoints"][0]["updates"][0]
        update["events"][0]["tokens"] = "another"
        self.assertFalse(analysis.identical(a, b, native=True))
        self.assertTrue(analysis.identical(a, b))
        update["output"] = "revised"
        self.assertFalse(analysis.identical(a, b))

    def test_timing_or_abandonment(self):
        a = sample()
        for key in ("timing_sha256", "text_sha256", "silero", "calls"):
            b = copy.deepcopy(a)
            b[0][key] = 1
            self.assertFalse(analysis.identical(a, b))
        b = copy.deepcopy(a)
        b[0]["abandoned"].append(capture())
        self.assertFalse(analysis.identical(a, b))

    def test_hypothesis(self):
        line = SimpleNamespace(
            text="Hello", start_time=0, duration=0.2, is_complete=False, is_new=True,
            is_updated=True, has_text_changed=True, words=[],
        )
        result = SimpleNamespace(lines=[line])
        a = telemetry.hypothesis(result)
        line.is_complete = True
        self.assertNotEqual(a, telemetry.hypothesis(result))
        line.is_complete = False
        line.text = "hello"
        self.assertNotEqual(a, telemetry.hypothesis(result))

    def test_ceiling_is_per_endpoint(self):
        requests = [capture(), capture()]
        requests[0]["ms"]["endpoint"] = 5
        requests[0]["updates"][0]["events"] = [event()]
        requests[1]["updates"].append(dict(requests[1]["updates"][0], stopping=True, events=[event()]))
        bound = analysis.ceiling(requests)
        self.assertEqual(bound["observed"]["p50"], 42.5)
        self.assertEqual(bound["stop_only"]["ms"]["p50"], 31.5)
        self.assertEqual(bound["optimistic"]["ms"]["p50"], 29)
        self.assertAlmostEqual(bound["optimistic"]["gain_ms"]["p95"], 21.15)

    def test_noise_floor(self):
        a, b = capture(), capture()
        b["ms"]["endpoint"] = 95
        noise = analysis.noise([a], [b])
        self.assertEqual(noise, 15)
        self.assertFalse(analysis.sufficient(100, 15, noise))
        self.assertTrue(analysis.sufficient(100, 15, 14.999))
        self.assertFalse(analysis.sufficient(200, 19.999, 10))
        self.assertFalse(analysis.sufficient(90, 14.999, 1))
        self.assertTrue(analysis.sufficient(200, 20, 19))

    def test_share_and_gate(self):
        rows = sample()
        bound = analysis.ceiling(rows[0]["endpoints"])
        report = probe(rows)
        self.assertEqual(report["by_phase"]["all"]["wall"]["replay_over_worker"], 0.11)
        self.assertEqual(report["by_phase"]["partial"]["cpu"]["replay_over_decode"], 0.4)
        self.assertTrue(all(analysis.gate([True], report, bound, 1).values()))
        self.assertFalse(all(analysis.gate([True, False], report, bound, 1).values()))
        self.assertFalse(all(analysis.gate([True], report, bound, 22).values()))
        e = rows[0]["endpoints"][0]["updates"][0]["events"][0]
        for key, value in (
            ("stale", 1), ("bad_shape", 1), ("invalidated", 0), ("key_exact", 0),
            ("value_exact", 0), ("prediction_exact", 0), ("compared", 0), ("identified", 0),
            ("decode_errors", 1), ("replayed", 2), ("logit_error", -1),
        ):
            with patch.dict(e, {key: value}):
                self.assertFalse(all(analysis.gate([True], probe(rows), bound, 1).values()), key)

    def test_epoch_reuse(self):
        rows = sample()
        update = rows[0]["endpoints"][0]["updates"][0]
        events = update["events"]
        events.append(event() | {"reset": 0, "before": 3, "frames": 6})
        self.assertEqual(probe(rows)["segment_count_mismatches"], 1)
        update["updated"] = 2
        self.assertEqual(probe(rows)["unsafe"], 1)
        events[-1]["epoch"] = 3
        self.assertEqual(probe(rows)["unsafe"], 0)

    def test_no_divergence(self):
        rows = sample()
        rows[0]["endpoints"][0]["updates"][0]["events"] = []
        bound = analysis.ceiling(rows[0]["endpoints"])
        self.assertFalse(analysis.gate([True], probe(rows), bound, 0)["diverged"])

    def test_synthetic_pilot(self):
        refs, prior = observations()
        rows = [r for batch in prior if batch["arm"] == "stock" for r in batch["primary"]]
        for row in rows:
            turn = row["endpoints"][0]
            turn.update(complete_trace=True, updates=capture()["updates"], capture_first=0)
        batches = [
            {"arm": arm, "block": block, "primary": copy.deepcopy(rows)}
            for block, arm in run.schedule("pilot")
        ]
        self.assertEqual([b["arm"] for b in batches], ["wheel_a", "shadow", "wheel_b"])
        for row in batches[1]["primary"]:
            row["endpoints"][0]["updates"][0]["events"] = [event()]
        logs = [{"arm": b["arm"], "cpu_s": 4, "wall_s": 160} for b in batches]
        data = analysis.comparison("pilot", refs, batches, logs)
        self.assertEqual(data, json.loads(json.dumps(data, allow_nan=False)))
        self.assertTrue(data["eligible"])
        self.assertEqual(data["ceiling"]["optimistic"]["gain_ms"]["p95"], 22)
        batches[1]["primary"][0]["endpoints"][0]["updates"][0]["events"][0]["key_exact"] = 0
        self.assertFalse(analysis.comparison("pilot", refs, batches, logs)["eligible"])
        batches[0]["primary"].pop()
        with self.assertRaises(ValueError):
            analysis.comparison("pilot", refs, batches, logs)

    def test_synthetic_timing(self):
        refs, prior = observations()
        order = run.schedule("paired")
        self.assertEqual(order, [(0, "native"), (0, "compact"), (1, "compact"), (1, "native")])
        for batch, (block, arm) in zip(prior, order, strict=True):
            self.assertEqual(batch["block"], block)
            batch["arm"] = arm
            for row in batch["primary"]:
                turn = row["endpoints"][0]
                update = capture()["updates"][0]
                data = event() | {"compared": 0}
                if arm == "compact":
                    data.update(cropped=3, replayed=0)
                update["events"] = [data]
                turn.update(complete_trace=True, updates=[update], capture_first=0)
        logs = [{"arm": b["arm"], "cpu_s": 4, "wall_s": 80} for b in prior]
        data = analysis.comparison("paired", refs, prior, logs, 3)
        self.assertTrue(data["criteria_met"])
        logs[1]["cpu_s"] = 4.1
        self.assertFalse(analysis.comparison("paired", refs, prior, logs, 3)["criteria_met"])
