import unittest
from copy import deepcopy
from threading import Event, current_thread
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from inkling_duplex.turn_encoder import TurnEncoder
from scripts import decode_d48 as run
from scripts import decode_d48_metrics as metrics
from scripts.decode_d48_lane import Lane, SIZES
from scripts.reasoning_audio_repair.common import pin, sha
from tests import test_decode_d47_results as prior


PACKETS = tuple(np.frombuffer(np.full(size, i / 100, "<f4").tobytes(), "<f4") for i, size in enumerate(SIZES))
PAYLOAD = b"".join(p.tobytes() for p in PACKETS)
PCM = sha(PAYLOAD)
WORDS = (("One", 0.0, 0.3), ("two", 0.4, 1.0))


class Recognizer:
    def __init__(self, *, block=False, fail=None):
        self.calls = []
        self.pcm = []
        self.ready = [Event() for _ in SIZES]
        self.started, self.resume = Event(), Event()
        if not block:
            self.resume.set()
        self.fail = fail
        self.active = None
        self.decoder = self.runtime = self.head = object()
        self.words = WORDS

    def log(self, event):
        self.calls.append((event, current_thread()))
        if self.fail == event:
            raise RuntimeError(event)

    def load(self):
        self.log("load")
        return self

    def begin(self):
        self.log("begin")
        self.active = self
        return self

    def push(self, block):
        index = len(self.pcm)
        self.started.set()
        if not self.resume.wait(2):
            raise AssertionError("Blocked test owner")
        self.log("push")
        self.pcm.append(block)
        self.ready[index].set()

    def finish(self):
        self.log("finish")
        self.active = None
        return SimpleNamespace(status="ok", speech=SimpleNamespace(text="One two", words=self.words))

    def cancel(self):
        self.log("cancel")
        self.active = None

    def close(self):
        self.log("close")
        self.active = self.decoder = self.runtime = self.head = None

    @property
    def names(self):
        return [name for name, _ in self.calls]


class TestLane(unittest.TestCase):
    def lane(self, reader, arm="worker", expected=PCM):
        lane = Lane(arm, reader.load, expected, {})
        self.addCleanup(lane.close)
        self.addCleanup(reader.resume.set)
        return lane.begin()

    def fill(self, lane, reader):
        for i, block in enumerate(PACKETS):
            lane.push(block)
            self.assertTrue(reader.ready[i].wait(2))

    def test_exact_delivery_and_native_lifetime_on_one_thread(self):
        for arm in ("serial", "worker"):
            with self.subTest(arm=arm):
                reader = Recognizer()
                lane = self.lane(reader, arm)
                self.fill(lane, reader)
                self.assertEqual(lane.finish().speech.words, WORDS)
                lane.close()
                lane.close()
                self.assertEqual(reader.names, ["load", "begin"] + ["push"] * 63 + ["finish", "close"])
                self.assertEqual(b"".join(block.tobytes() for block in reader.pcm), PAYLOAD)
                self.assertEqual(lane.log["words_sha256"], pin(WORDS))
                owner = reader.calls[0][1]
                self.assertEqual({t for _, t in reader.calls}, {owner})
                self.assertEqual(owner is current_thread(), arm == "serial")
                self.assertEqual(owner.is_alive(), arm == "serial")
                self.assertTrue(lane.log["released"])
                self.assertEqual(lane.log["joined"], arm == "worker")

    def test_four_including_running_and_no_fifth_or_fallback(self):
        reader = Recognizer(block=True)
        lane = self.lane(reader)
        lane.push(PACKETS[0])
        self.assertTrue(reader.started.wait(2))
        for block in PACKETS[1:4]:
            lane.push(block)
        with self.assertRaisesRegex(ValueError, "asr_queue_full"):
            lane.push(PACKETS[4])
        self.assertEqual(lane.log["peak_reserved"], 4)
        self.assertEqual(len(lane.log["calls"]), 4)
        reader.resume.set()
        lane.close()
        self.assertEqual(reader.names, ["load", "begin", "push", "cancel", "close"])
        self.assertFalse(reader.calls[0][1].is_alive())

    def test_cancel_fences_backlog_and_prevents_reuse(self):
        reader = Recognizer(block=True)
        lane = self.lane(reader)
        lane.push(PACKETS[0])
        self.assertTrue(reader.started.wait(2))
        lane.push(PACKETS[1])
        lane.cancel()
        lane.cancel()
        with self.assertRaises(ValueError):
            lane.push(PACKETS[2])
        reader.resume.set()
        lane.close()
        with self.assertRaises(ValueError):
            lane.finish()
        self.assertEqual(reader.names.count("push"), 1)
        self.assertNotIn("finish", reader.names)
        self.assertIsNone(reader.active)

    def test_worker_fault_stops_queued_packets(self):
        reader = Recognizer(block=True, fail="push")
        lane = self.lane(reader)
        for block in PACKETS[:4]:
            lane.push(block)
        self.assertTrue(reader.started.wait(2))
        reader.resume.set()
        with self.assertRaisesRegex(RuntimeError, "push"):
            lane._pending[0].result(timeout=2)
        with self.assertRaisesRegex(RuntimeError, "push"):
            lane.push(PACKETS[4])
        lane.close()
        self.assertEqual(reader.names, ["load", "begin", "push", "cancel", "close"])
        self.assertEqual(lane.log["failure"], "RuntimeError")

    def test_rejects_writable_views_full_future_backing_and_wrong_size(self):
        for block in (PACKETS[0].copy(), np.frombuffer(PAYLOAD, "<f4")[:1280], PACKETS[-1]):
            with self.subTest(size=block.nbytes):
                reader = Recognizer()
                lane = self.lane(reader)
                with self.assertRaisesRegex(ValueError, "asr_packet"):
                    lane.push(block)
                lane.close()
                self.assertNotIn("push", reader.names)

    def test_missing_duplicate_or_reordered_packet_cannot_finish(self):
        for sequence in (PACKETS[:-1], (PACKETS[0],) + PACKETS[:-1], (PACKETS[1], PACKETS[0]) + PACKETS[2:]):
            reader = Recognizer()
            lane = self.lane(reader, "serial")
            with self.assertRaises(ValueError):
                for block in sequence:
                    lane.push(block)
                lane.finish()
            lane.close()
            self.assertNotIn("finish", reader.names)

    def test_alignment_is_required_and_unmodified(self):
        for words in ((), (("Different", 0.0, 0.3),), (("One", 0.0, 0.7), ("two", 0.4, 1.0))):
            reader = Recognizer()
            reader.words = words
            lane = self.lane(reader, "serial")
            self.fill(lane, reader)
            with self.assertRaises(ValueError):
                lane.finish()
            lane.close()

    def test_load_begin_finish_and_close_faults_join_the_owner(self):
        for stage in ("load", "begin", "finish", "close"):
            with self.subTest(stage=stage):
                reader = Recognizer(fail=stage)
                with self.assertRaisesRegex(RuntimeError, stage):
                    lane = Lane("worker", reader.load, PCM, {})
                    try:
                        lane.begin()
                        self.fill(lane, reader)
                        lane.finish()
                    finally:
                        lane.close()
                self.assertFalse(reader.calls[0][1].is_alive())

    def test_capture_uses_original_pacing_handoff_and_detach(self):
        for arm in ("serial", "worker"):
            reader, listener = Recognizer(), []
            elapsed = [17]

            def wait(seconds):
                self.assertTrue(0 < seconds <= 0.08)
                elapsed[0] += round(seconds * 1e9)

            def observe(block):
                self.assertTrue(reader.ready[len(listener)].wait(2))
                listener.append(block)
                return np.arange(8, dtype=np.float32).reshape(1, 8)

            source = TurnEncoder(SimpleNamespace(stream=lambda: SimpleNamespace(push=observe, finish=observe)))
            source.take = Mock(side_effect=AssertionError("replay"))
            trace = {"memory": {}, "arm": arm}
            with patch.object(run.paced, "checkpoint"):
                origin, text = run.capture(source, reader.load, PAYLOAD, PCM, trace, now=lambda: elapsed[0], wait=wait)
            self.assertEqual((origin, text), (17, "One two"))
            self.assertEqual([x[0] for x in trace["lane"]["calls"]], list(metrics.DUE))
            self.assertEqual(b"".join(block.tobytes() for block in listener), PAYLOAD)
            self.assertEqual(trace["cue"]["asr_sha256"], sha(text.encode()))
            self.assertTrue(trace["asr_closed"])
            self.assertIsNone(source._reader)
            self.assertIsNone(source._latest)
            source.take.assert_not_called()

    def test_pre_capture_failure_also_releases_owner(self):
        reader = Recognizer()
        with patch.object(run.paced, "checkpoint", side_effect=ValueError("stop")):
            with self.assertRaisesRegex(ValueError, "stop"):
                run.capture(None, reader.load, PAYLOAD, PCM, {"arm": "worker", "memory": {}})
        self.assertEqual(reader.names, ["load", "close"])
        self.assertFalse(reader.calls[0][1].is_alive())


def trace_for(index):
    trace = prior.turn(index, "preview")
    arm = metrics.ORDER[index]
    worker = arm == "worker"
    calls, blocks = [], []
    done = last = 0
    for i, due in enumerate(metrics.DUE):
        front = max(due, done)
        admit = front + 1
        start = max(admit, last)
        last = start + (161_000_000 if i == 12 else 1_000_000)
        api = 5 if worker else last - front + 1
        done = front + api + (35_000_000 if i == 61 else 1_000_000)
        calls.append([admit, start, last, 1])
        blocks.append([front, done, api])
    trace.update(
        arm=arm, blocks=blocks, finish_begin_ns=done + 3, recognized_ns=done + 11, cue_ns=done + 16,
        closed_ns=done + 20, request_ns=done + 26, verified_ns=done + 141, turn_wall_ns=done + 137,
        foreground_thread_cpu_ns=75, admitted_to_capture_ns=500 + index * 5_100_000_000,
    )
    trace["lane"] = {
        "arm": arm, "released": True, "joined": worker, "separate_thread": worker, "completed": 63,
        "pcm_sha256": prior.SIGNATURE["input_pcm_sha256"], "words_sha256": pin(WORDS), "origin": "capture",
        "calls": calls, "peak_reserved": 3 if worker else 1, "drain_begin_ns": done + 3, "drained_ns": done + 4,
        "stages": {"load": [-10, -5, 1], "begin": [-3, -1, 1], "finish": [done + 6, done + 8, 1],
                   "close": [done + 17, done + 18, 1]},
    }
    return trace


def observe(trace):
    timing = run.paced.timings(trace, prior.SIGNATURE)
    return metrics.observation(trace, timing, prior.SIGNATURE["input_pcm_sha256"])


class TestClocks(unittest.TestCase):
    def test_service_completion_and_variable_deadlines_are_distinct(self):
        row, blocks = observe(trace_for(2))
        counts = row["counts"]
        self.assertEqual(counts["foreground_over_80ms"], 0)
        self.assertEqual(counts["asr_call_over_80ms"], 1)
        self.assertEqual(counts["asr_completion_over_80ms"], 2)
        self.assertEqual(counts["foreground_missed_next"], 1)
        self.assertEqual(counts["asr_missed_next"], 2)
        self.assertEqual(counts["both_missed_next"], 3)
        self.assertEqual(counts["peak_inflight"], 3)
        self.assertEqual(counts["peak_inflight_pcm_bytes"], 15360)
        self.assertEqual(blocks["inflight"][12:15], [1, 2, 3])
        self.assertEqual(row["ns"]["tail_start_late"], 15_000_005)
        self.assertEqual(row["ns"]["api_push"], 315)
        self.assertEqual(row["ns"]["owner_push"], 223_000_000)
        self.assertGreater(row["ns"]["turn_wall"], row["ns"]["turn_cpu"])

    def test_no_credit_for_unfinished_or_impossible_calls(self):
        for path, value in (
            (("calls", 0, 0), 0), (("calls", 13, 1), metrics.DUE[13] + 1),
            (("calls", 2, 2), False), (("calls", -1, 2), 6_000_000_000),
            (("stages", "begin", 0), 1), (("drained_ns",), 0),
            (("peak_reserved",), 2), (("joined",), False), (("separate_thread",), False),
            (("completed",), 62), (("pcm_sha256",), sha(b"other")),
        ):
            with self.subTest(path=path):
                trace = trace_for(2)
                current = trace["lane"]
                for part in path[:-1]:
                    current = current[part]
                current[path[-1]] = value
                with self.assertRaises(ValueError):
                    observe(trace)

    def test_outstanding_tail_counts_toward_drain(self):
        trace = trace_for(2)
        trace["lane"]["calls"][-1][2] = trace["lane"]["drained_ns"]
        row, _ = observe(trace)
        self.assertEqual(row["counts"]["pending_at_drain"], 1)
        self.assertEqual(row["ns"]["final_call_outstanding"], 1)
        self.assertEqual(row["ns"]["terminal_drain"], 1)
        self.assertEqual(row["ns"]["tail_asr_completion"], row["ns"]["tail_foreground_completion"] + 4)

    def test_first_is_separate_and_pair_directions_are_fixed(self):
        rows = [observe(trace_for(i))[0] for i in range(9)]
        rows[0]["ns"]["turn_cpu"] = 500_000
        report = metrics.summary(rows)
        self.assertTrue(report["foreground_screen"])
        self.assertEqual(report["warm_total_ns"]["serial"]["turn_cpu"], 2000)
        self.assertEqual([row["indices"] for row in report["paired"]], [[1, 2], [4, 3], [6, 5], [7, 8]])
        self.assertTrue(all(p["worker_minus_serial_ns"]["max_lateness"] < 0 for p in report["paired"]))
        rows[5]["words_sha256"] = sha(b"changed")
        with self.assertRaises(ValueError):
            metrics.summary(rows)

    def test_timing_misses_are_negative_measurements(self):
        baseline = [observe(trace_for(i))[0] for i in range(9)]
        for key, value, gate in (
            ("max_full_tick_foreground", 80_000_001, "foreground"), ("max_lateness", 80_000_001, "late_start"),
            ("turn_cpu", 701, "cpu"), ("projected_stall", 1, "stall"),
        ):
            rows = deepcopy(baseline)
            rows[2]["ns"][key] = value
            report = metrics.summary(rows)
            self.assertFalse(report["foreground_screen"])
            self.assertFalse(report["gates"][gate])
        for serial, worker in metrics.PAIRS:
            baseline[worker]["ns"]["end_to_ready"] = baseline[serial]["ns"]["end_to_ready"] + 80_000_001
        report = metrics.summary(baseline)
        self.assertFalse(report["gates"]["median_ready"])
        self.assertFalse(report["gates"]["worst_ready"])
        self.assertEqual(len(report["warm"]), 8)
