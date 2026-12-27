from __future__ import annotations

import ast
import os
import sys
import unittest
from array import array
from collections import Counter
from concurrent.futures import Future
from datetime import UTC, datetime, timedelta
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock, patch

from . import analysis, cohort, guard, plan, run


class Predicate(unittest.TestCase):
    def test_zero_sign_and_duration(self):
        for lengths in plan.SPEC["lengths"]:
            for n in lengths:
                pcm = array("f", [0.0, -0.0]) * ((n + 1) // 2)
                del pcm[n:]
                self.assertTrue(guard.all_zero(pcm))
                self.assertTrue(guard.exact_silence(0, (n + 0.1) / 16000, pcm))
                self.assertFalse(guard.exact_silence(0, (n - 0.1) / 16000, pcm))
                pcm[-1] = 1 / 32768
                self.assertFalse(guard.all_zero(pcm))

    def test_subnormals_nonfinite_and_dc_are_never_muted(self):
        for word in (1, 0x80000001, 0x7FC00000, 0x7F800000, 0xFF800000, 0x3F800000):
            pcm = memoryview(array("I", [0, 0x80000000, word])).cast("B").cast("f")
            self.assertFalse(guard.all_zero(pcm))
        for depth in (-1 / 32768, 2**-30, 1 / 256):
            self.assertFalse(guard.all_zero(array("f", [depth]) * 32))

    def test_invalid_shapes_and_bounds_pass_through(self):
        audio = array("f", [0.0]) * 64
        for bad in (
            None, [], array("f"), bytes(256), array("d", [0.0]), memoryview(audio)[::2],
            memoryview(audio).cast("B").cast("f", shape=[2, 32]),
        ):
            self.assertFalse(guard.all_zero(bad))
        for start, end in ((0, 0), (-0.1, 0.1), (0, float("nan")), (0, float("inf")), (0, 1)):
            self.assertFalse(guard.exact_silence(start, end, audio))


class Routing(unittest.TestCase):
    def setUp(self):
        self.raw = SimpleNamespace(
            _lock=Lock(), _pending=None, _audio=object(), _recognized=object(), _key=(0, 1),
            prefetch=Mock(return_value=True), recognition=Mock(return_value=SimpleNamespace(text="kept", words=())),
            close=Mock(),
        )
        self.empty = SimpleNamespace(text="", words=())
        self.route = guard.ExactZeroASR(self.raw, self.empty)
        self.audio = array("f", [0.0]) * 16000
        self.capture = SimpleNamespace(_start=0.0, _cursor=0.968, reset=Mock())

    def test_zero_prefix_does_not_submit_work(self):
        self.assertFalse(self.route.prefetch(0, 1, self.audio))
        self.raw.prefetch.assert_not_called()
        self.assertIs(self.route.recognition(0, 1, self.audio, capture=self.capture), self.empty)
        self.capture.reset.assert_called_once()
        self.assertEqual(self.route.recognize(0, 1, self.audio), ("", []))
        self.raw.recognition.assert_not_called()
        self.assertEqual((self.raw._key, self.raw._recognized, self.raw._audio), (None, None, None))
        self.assertEqual((self.route.rejected, self.route.blocked, self.route.retired), (1, 2, 1))

    def test_nonzero_exact_delegation(self):
        self.audio[-1] = -1 / 32768
        self.assertTrue(self.route.prefetch(0, 1, self.audio))
        output = self.route.recognition(0, 1, self.audio, capture=self.capture)
        self.assertIs(output, self.raw.recognition.return_value)
        self.raw.recognition.assert_called_once_with(0, 1, self.audio, capture=self.capture)
        self.capture.reset.assert_not_called()
        self.assertEqual(self.route.blocked, 0)
        self.route.close()
        self.raw.close.assert_called_once()

    def test_old_clocks_do_not_retire_later_capture(self):
        self.capture._start = 0.01
        self.route.recognition(0, 1, self.audio, capture=self.capture)
        self.capture._start = 0.0
        self.capture._cursor = 1.01
        self.route.recognition(0, 1, self.audio, capture=self.capture)
        self.capture.reset.assert_not_called()

    def test_pending_cancel_and_late_result_detachment(self):
        for state in ("queued", "running", "finished"):
            future = Future()
            if state == "running":
                future.set_running_or_notify_cancel()
            elif state == "finished":
                future.set_result("earlier")
            self.raw._pending = ((0, 1), object(), future)
            self.assertIs(self.route.recognition(0, 1, self.audio), self.empty)
            self.assertIsNone(self.raw._pending)
            self.assertEqual(future.cancelled(), state == "queued")
            if state == "running":
                future.set_result("late")
            self.assertIsNone(self.raw._recognized)
        self.assertEqual((self.route.detached, self.route.cancelled), (3, 1))

    def test_same_interval_revision_is_not_muted(self):
        self.assertFalse(self.route.prefetch(0, 1, self.audio))
        self.audio[511] = 1 / 32768
        self.assertEqual(self.route.recognize(0, 1, self.audio)[0], "kept")
        self.audio[511] = -0.0
        self.assertEqual(self.route.recognize(0, 1, self.audio)[0], "")


class Safety(unittest.TestCase):
    def test_no_corpus_activity(self):
        for event in ("open", "os.listdir", "os.scandir"):
            for path in ("H_C_R_C", "Map-Task", b"maptask"):
                with self.assertRaises(PermissionError):
                    plan.no_corpus_access(event, (path,))
            plan.no_corpus_access(event, ("commands",))
            plan.no_corpus_access(event, (42,))

    def test_scheduled_interval_only(self):
        instant = datetime(2027, 1, 1, tzinfo=UTC)
        span = [instant.isoformat(), (instant + timedelta(seconds=180)).isoformat()]
        with patch.dict(os.environ, {}), patch.object(plan.source, "read", return_value={"prepare": span}):
            self.assertEqual(plan.slot("prepare", at=instant), span)
            for delta in (-1, 180):
                with self.assertRaises(SystemExit):
                    plan.slot("prepare", at=instant + timedelta(seconds=delta))
            span[1] = (instant + timedelta(seconds=181)).isoformat()
            with self.assertRaises(SystemExit):
                plan.slot("prepare", at=instant)

    def test_exposure_and_balanced_labels(self):
        index = [
            {"ref": word, "speaker": str(i), "path": f"{word}/{i}"}
            for word in cohort.sources.WORDS for i in range(88)
        ]
        seen = set(map(str, range(64)))
        rows = cohort.subset(index, seen)
        self.assertEqual(rows, cohort.subset(index[::-1], seen))
        self.assertEqual(len({r["speaker"] for r in rows} - seen), 16)
        self.assertEqual(Counter(r["ref"] for r in rows), Counter(dict.fromkeys(cohort.sources.WORDS, 2)))
        self.assertEqual(Counter((r["block"], r["index"]) for r in rows), Counter(
            (b, i) for b in (0, 1) for i in range(8)
        ))
        with self.assertRaises(ValueError):
            cohort.subset([r for r in index if r["ref"] != "up"], seen)

    def test_duration_novelty_and_budget(self):
        lengths = [n for group in plan.SPEC["lengths"] for n in group]
        self.assertEqual(len(set(lengths)), 16)
        self.assertTrue(set(lengths).isdisjoint(plan.SPEC["prior"]["not_retested"] + [16000]))
        self.assertLess(sum(run.budget(panel(), i) for i, _ in plan.ORDER) + 20, plan.SPEC["slot_max_s"]["paired"])

    def test_stdlib_only_and_syntax(self):
        self.assertFalse({"torch", "numpy", "moonshine_voice"} & set(sys.modules))
        for path in plan.CODE.glob("*.py"):
            ast.parse(path.read_bytes())


def panel():
    rows = []
    for block, lengths in enumerate(plan.SPEC["lengths"]):
        for i, length in enumerate(lengths):
            for kind in ("word", "zero", "lsb" if i < 4 else "quiet"):
                key = f"{block}-{kind}-{i}"
                rows.append({
                    "block": block, "kind": kind, "index": i, "id": key, "pcm": key,
                    "samples": 18560 if kind == "word" else length, "speaker": f"{block}-{i}",
                })
    return rows


def output(kind, blocked):
    return {"digest": "empty" if blocked else kind, "text": not blocked, "words": int(not blocked)}


def probes(gate):
    matching = {}
    for kind in analysis.GROUPS:
        blocked = gate and kind == "zero"
        matching[kind] = {
            "accepted": not blocked, "hits": int(not blocked), "calls": int(not blocked), "cache": int(not blocked),
            "output": output(kind, blocked), "guard_retired": blocked, "status": "cancelled",
            "repeat_equal": True, "pending": False, "error": None, "draining": False,
        }
    return {
        "wall_ms": 90, "cpu_ms": 23,
        "cancel": {"declined": True, "status": "cancelled", "error": None, "draining": False, "retirements": 1},
        "prefetch": matching,
        "zero_to_signal": {"accepted": not gate, "calls": 2 - gate, "hits": 0, "pending": False,
                           "output": output("lsb", False)},
        "signal_to_zero": {"accepted": True, "calls": 2 - gate, "hits": 0, "pending": False,
                           "output": output("zero", gate)},
        "in_flight": {"detached": True, "empty": True, "fresh": True, "hits": 0, "cache": 0} if gate else None,
    }


def synthetic(rows, block, arm):
    primary, shadow = [], []
    for r in rows:
        if r["block"] != block:
            continue
        blocked = arm == "zero" and r["kind"] == "zero"
        speech = r["kind"] == "word"
        n = r["samples"]
        trace = {
            "status": "cancelled" if blocked else "ok", "error": None, "draining": False,
            "received": n, "consumed": 0 if blocked else n,
        }
        primary.append({
            "id": r["id"], "kind": r["kind"], "samples": n, "lexical": int(not blocked),
            "edits": 0 if speech else None, "output": output(r["kind"], blocked), "blocked": int(blocked),
            "calls": 0, "repeat_transcriptions": 0, "word_calls": 0, "retired": True,
            "trace": trace, "threads": 2, "ms": {
                "endpoint": 15, "wall": n / 16 + 15, "cpu": 10, "callback": 0.3, "arrival_lag": 0.1,
            },
        })
        shadow.append({
            "id": r["id"], "kind": r["kind"], "opens": int(speech), "endpoints": int(speech),
            "exact_zero_endpoints": 0, "cross_boundary_endpoints": 0, "carried": False, "peak_probability": float(speech),
        })
    return {
        "arm": arm, "block": block, "primary": primary, "startup": {"warmup": "empty"}, "process_cpu_ms": 1000,
        "adapter_counts_through_primary": dict(Counter(["empty", *(p["trace"]["status"] for p in primary)])),
        "checks": probes(arm == "zero"),
        "admission": {"isolated": shadow, "continuous": shadow, "wall_ms": 50, "cpu_ms": 50},
    }


class Decisions(unittest.TestCase):
    def setUp(self):
        self.rows = panel()
        self.batches = [synthetic(self.rows, i, arm) for i, arm in plan.ORDER]

    def test_complete_and_sanitized(self):
        self.assertEqual(cohort.validate(self.rows)["speakers"], 16)
        result = analysis.compare(self.rows, self.batches)
        self.assertEqual(result["decision"]["outcome"], "forced_endpoint_reduction")
        self.assertEqual(result["decision"]["isolated_zero_endpoints"], 0)
        self.assertEqual(result["decision"]["isolated_word_openings"], 16)
        self.assertFalse(result["decision"]["live_claim"])
        self.assertNotIn("digest", result["probes"][0]["prefetch"]["lsb"]["output"])

    def test_duration_or_source_mismatch(self):
        self.rows[0]["pcm"] = self.rows[1]["pcm"]
        with self.assertRaises(ValueError):
            cohort.validate(self.rows)
        self.batches[0]["primary"][0]["samples"] = 500
        with self.assertRaises(ValueError):
            analysis.compare(self.rows, self.batches)

    def test_one_changed_nonsilent_word_or_clock_blocks(self):
        for kind in ("lsb", "quiet", "word"):
            row = next(x for x in self.batches[1]["primary"] if x["kind"] == kind)
            with patch.dict(row["output"], {"digest": "changed"}):
                result = analysis.compare(self.rows, self.batches)
                self.assertFalse(result["decision"]["gates"]["nonzero_exact"])

    def test_bad_retirement_or_prefetch_blocks(self):
        row = next(x for x in self.batches[1]["primary"] if x["kind"] == "zero")
        with patch.dict(row, {"retired": False}):
            self.assertEqual(analysis.compare(self.rows, self.batches)["decision"]["outcome"], "no_go")
        for k, update in (
            ("cancel", {"draining": True}), ("in_flight", {"fresh": False}), ("signal_to_zero", {"hits": 1}),
        ):
            with patch.dict(self.batches[1]["checks"][k], update):
                self.assertFalse(analysis.compare(self.rows, self.batches)["decision"]["gates"]["prefetch_and_cancellation"])

    def test_arrival_cost_and_missing_opportunity(self):
        row = self.batches[1]["primary"][0]
        with patch.dict(row["ms"], {"callback": 33, "cpu": 5000}):
            gates = analysis.compare(self.rows, self.batches)["decision"]["gates"]
            self.assertFalse(gates["nonzero_cpu"])
            self.assertFalse(gates["no_added_callback_overruns"])
        for batch in self.batches:
            for row in batch["primary"]:
                if row["kind"] == "zero":
                    row["lexical"] = 0
                    row["output"] = output("zero", True)
        self.assertEqual(analysis.compare(self.rows, self.batches)["decision"]["outcome"], "no_forced_lexical_opportunity")
