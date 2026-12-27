import json
import sys
import unittest
from concurrent.futures import Future
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

from reasoning_gap_fusion import decide
from reasoning_gap_smart_live import (
    ARTIFACT,
    MAX_AUDIO,
    PACKET,
    SmartDeadline,
    SmartRule,
)

from inkling_duplex.turns import TurnSettings, TurnTaker


class Voice:
    def __init__(self):
        self.resets = 0

    def feed(self, x):
        return float(x[0])

    def reset(self):
        self.resets += 1


class Turn:
    def __init__(self, p=0.95):
        self.p = p
        self.windows = []

    def probability(self, audio):
        self.windows.append(audio.copy())
        if isinstance(self.p, Exception):
            raise self.p
        return self.p


class Manual:
    def __init__(self, *, immediate=False):
        self.queue = []
        self.immediate = immediate
        self.count = 0

    def submit(self, fn, *args):
        self.count += 1
        future = Future()
        future.set_running_or_notify_cancel()
        self.queue.append((future, fn, args))
        if self.immediate:
            self.complete()
        return future

    def complete(self):
        future, fn, args = self.queue.pop(0)
        try:
            future.set_result(fn(*args))
        except (RuntimeError, ValueError, TypeError) as exc:
            future.set_exception(exc)


def frame(p):
    return np.full(PACKET, p, dtype=np.float32)


def push(gate, *track):
    for p in track:
        gate.feed(frame(p))


class SmartDeadlineTests(unittest.TestCase):
    def gate(self, p=0.95, *, immediate=False, timer=lambda: 0):
        worker = Manual(immediate=immediate)
        turn = Turn(p)
        gate = SmartDeadline.bind(Voice(), turn, executor=worker, timer=timer)
        self.addCleanup(gate.close)
        return gate, worker, turn

    def test_calibration_matches_original_on_synthetic_values(self):
        rule = SmartRule.load()
        model = json.loads(ARTIFACT.read_bytes())["model"]
        for j in range(1001):
            p = j / 1000
            self.assertEqual(rule.wait(p), decide(model, SimpleNamespace(p=p)))
        for invalid in (None, -1.0, 2.0, float("inf"), float("nan")):
            with self.assertRaises((ValueError, TypeError)):
                rule.wait(invalid)

    def test_no_input_no_voice_short_burst_and_silent_audio(self):
        gate, worker, _ = self.gate()
        self.assertEqual(gate.report()["smart_requests"], [])
        with self.assertRaises(ValueError):
            gate.deadline(0, 0)
        for audio in (
            None,
            np.zeros(0),
            np.ones(400, np.float32),
            frame(np.nan),
            frame(np.inf),
            np.ones((PACKET, 1), np.float32),
            np.ones(PACKET),
        ):
            with self.assertRaises(ValueError):
                gate.feed(audio)
        self.assertEqual(gate.clock.time, 0)
        push(gate, *([0] * 250 + [1] * 3 + [0] * 50))
        self.assertEqual(worker.count, 0)
        self.assertEqual(gate.report()["decisions"], [])
        gate.reset()
        sequence = iter([1] * 4 + [0] * 20)
        gate.vad.feed = lambda _: next(sequence)
        push(gate, *([0] * 24))
        self.assertEqual(worker.count, 0)
        self.assertEqual(gate.report()["smart_requests"][0]["status"], "no_audio")
        self.assertEqual(gate.report()["decisions"], [])

    def test_single_call_uses_only_first_check_then_releases_once(self):
        gate, worker, turn = self.gate()
        push(gate, *([1] * 5 + [0] * 6))
        self.assertEqual(worker.count, 0)
        push(gate, 0)
        self.assertEqual(worker.count, 1)
        self.assertIsNone(gate.deadline(0.16, 0.384))
        push(gate, 0)
        worker.complete()
        push(gate, 0)
        expected = (5 + gate.rule.wait(turn.p)) * 32
        self.assertEqual(gate.deadline(0.16, 0.448), expected / 1000)
        self.assertEqual(gate.deadline(0.16, 0.448), expected / 1000)
        self.assertEqual(len(turn.windows[0]), 12 * PACKET)
        push(gate, *([0] * 80))
        self.assertEqual(worker.count, 1)
        info = gate.report()
        self.assertEqual(info["submitted"], 1)
        self.assertEqual(info["smart_requests"][0]["release_ms"], expected)
        self.assertEqual(info["decisions"][-1]["release_ms"], expected)
        self.assertIsNone(gate.deadline(0.16, 94 * 0.032))
        with self.assertRaises(ValueError):
            gate.deadline(0.16, 0.448)
        with self.assertRaises(ValueError):
            gate.deadline(0.128, 94 * 0.032)

    def test_stale_worker_cannot_force_release_of_silent_audio(self):
        gate, worker, _ = self.gate()
        push(gate, *([1] * 4 + [0] * 7))
        self.assertEqual(worker.count, 1)
        gate.reset()
        sequence = iter([1] * 4 + [0] * 20)
        gate.vad.feed = lambda _: next(sequence)
        push(gate, *([0] * 24))
        self.assertEqual(worker.count, 1)
        self.assertEqual(gate.report()["smart_requests"][0]["status"], "no_audio")
        self.assertEqual(gate.report()["decisions"], [])
        worker.complete()
        gate.vad.feed = Voice().feed
        push(gate, 0)
        self.assertEqual(gate.report()["stale_jobs"], 1)
        self.assertIsNone(gate.deadline(0.128, 0.8))

    def test_exact_first_window_survives_wrap_and_mutated_source(self):
        gate, worker, turn = self.gate()
        voice = frame(1)
        for i in range(994):
            voice[1] = i
            gate.feed(voice)
        push(gate, *([0] * 7))
        item = gate.report()["smart_requests"][0]
        self.assertEqual(item["right"], int(1001 * 512 / 16000 * 16000))
        self.assertEqual(item["right"] - item["left"], MAX_AUDIO)
        voice.fill(-2)
        push(gate, 0, 0)
        worker.complete()
        chosen = turn.windows[0]
        self.assertEqual(len(chosen), MAX_AUDIO)
        self.assertEqual(chosen[2], 751)
        self.assertEqual(chosen[-7 * 512], 1)
        self.assertTrue(np.all(chosen[-7 * 512 + 1 :] == 0))

    def test_only_new_burst_with_300ms_prefix_after_cancel(self):
        gate, worker, turn = self.gate(immediate=True)
        push(gate, *([1] * 22 + [0] * 9 + [1] * 5 + [0] * 7))
        self.assertEqual(worker.count, 2)
        item = gate.report()["smart_requests"][1]
        left = int((32 * 512 / 16000 - 0.032 - 0.3) * 16000)
        self.assertEqual(item["left"], left)
        self.assertEqual(len(turn.windows[1]), 43 * 512 - left)
        self.assertEqual(gate.report()["smart_requests"][0]["cancelled_ms"], 32 * 32)

    def test_resume_wins_at_release_packet(self):
        gate, _, turn = self.gate(immediate=True)
        delay = gate.rule.wait(turn.p)
        push(gate, *([1] * 6 + [0] * (delay - 1) + [1] + [0] * 50))
        result = gate.report()
        self.assertIsNone(result["decisions"][-1]["release_ms"])
        self.assertEqual(result["decisions"][-1]["cancelled_ms"], (6 + delay) * 32)
        self.assertEqual(len(result["smart_requests"]), 1)
        self.assertEqual(result["smart_requests"][0]["cancelled_ms"], (6 + delay) * 32)

    def test_cancel_pending_ignores_completed_stale_future(self):
        gate, worker, _ = self.gate()
        push(gate, *([1] * 5 + [0] * 7))
        worker.complete()
        push(gate, *([1] * 5 + [0] * 7))
        self.assertEqual(gate.report()["stale_jobs"], 1)
        self.assertEqual(worker.count, 2)
        worker.complete()
        push(gate, *([0] * 50))
        first, second = gate.report()["smart_requests"]
        self.assertEqual(first["status"], "cancelled")
        self.assertNotIn("release_ms", first)
        self.assertEqual(second["status"], "smart")
        self.assertIn("release_ms", second)

    def test_busy_never_queues_or_retries_late_work(self):
        gate, worker, _ = self.gate()
        push(gate, *([1] * 5 + [0] * 7 + [1] * 5 + [0] * 7))
        self.assertEqual(worker.count, 1)
        worker.complete()
        push(gate, *([0] * 30))
        self.assertEqual(worker.count, 1)
        self.assertEqual(gate.report()["stale_jobs"], 1)
        first, second = gate.report()["smart_requests"]
        self.assertNotIn("release_ms", first)
        self.assertEqual(second["status"], "worker_busy")
        self.assertEqual(second["release_ms"], (17 + 19) * 32)

    def test_audio_clock_timeout_drops_result_and_resets_after_next_voice(self):
        gate, worker, _ = self.gate()
        push(gate, *([1] * 4 + [0] * 11))
        self.assertEqual(gate.deadline(0.128, 0.480), 0.736)
        worker.complete()
        push(gate, *([0] * 45 + [1] * 4 + [0] * 7))
        self.assertEqual(worker.count, 2)
        self.assertEqual(gate.report()["smart_requests"][0]["status"], "timeout")
        self.assertEqual(gate.report()["smart_requests"][0]["release_ms"], 736)
        self.assertEqual(gate.report()["smart_requests"][1]["status"], "pending")

    def test_wall_time_limit_accepts_equal_completion_only(self):
        for ms, expected in ((128, "smart"), (129, "timeout")):
            time = [0]
            gate, worker, _ = self.gate(timer=lambda clock=time: clock[0])
            push(gate, *([1] * 4 + [0] * 7))
            time[0] = ms * 1_000_000
            worker.complete()
            push(gate, 0)
            self.assertEqual(gate.report()["smart_requests"][0]["status"], expected)

    def test_worker_error_and_invalid_probabilities_fall_back(self):
        for p in (RuntimeError("failure"), 1.1, -0.1, float("nan")):
            gate, worker, _ = self.gate(p, immediate=True)
            push(gate, *([1] * 4 + [0] * 50))
            item = gate.report()["smart_requests"][0]
            self.assertEqual((item["status"], item["wait_ms"]), ("worker_error", 608))
            self.assertEqual(worker.count, 1)

    def test_reset_does_not_reuse_fields_from_prior_session(self):
        gate, worker, _ = self.gate()
        push(gate, *([1] * 4 + [0] * 7))
        gate.reset()
        self.assertEqual(gate.vad.resets, 1)
        self.assertEqual(gate.report()["smart_requests"], [])
        push(gate, *([1] * 4 + [0] * 7))
        worker.complete()
        push(gate, *([0] * 18))
        info = gate.report()
        self.assertEqual(info["smart_requests"][0]["status"], "worker_busy")
        self.assertEqual(info["stale_jobs"], 1)
        gate.close()
        gate.close()
        with self.assertRaises(RuntimeError):
            gate.feed(frame(1))

    def test_real_worker_does_not_block_callback(self):
        entered, allow, done = Event(), Event(), Event()

        def blocked(_):
            entered.set()
            allow.wait(timeout=1)
            done.set()
            return 0.8

        gate = SmartDeadline(Voice(), blocked)
        try:
            push(gate, *([1] * 4 + [0] * 7))
            self.assertTrue(entered.wait(timeout=1))
            push(gate, *([0] * 4))
            self.assertFalse(done.is_set())
            self.assertEqual(gate.report()["smart_requests"][0]["status"], "timeout")
            gate.close()
            self.assertFalse(done.is_set())
        finally:
            allow.set()
            self.assertTrue(done.wait(timeout=1))
            gate.close()

    def test_turn_taker_receives_one_deadline_without_duplicate_smart_call(self):
        gate, worker, turn = self.gate(immediate=True)
        settings = TurnSettings(end_silence_s=0.224, max_silence_s=3.04)

        def forbidden(*args):
            self.fail("Unexpected repeated call")

        control = TurnTaker(settings, forbidden, forbidden, deadline=gate.deadline)
        log = []
        for j, p in enumerate([1] * 6 + [0] * 60, start=1):
            log += control.step(j * 0.032, gate.feed(frame(p)), 0.032, False)
        self.assertEqual(worker.count, 1)
        self.assertEqual([r.kind for r in log], ["candidate", "endpoint"])
        self.assertAlmostEqual(log[1].t, (6 + gate.rule.wait(turn.p)) * 0.032)


if __name__ == "__main__":
    unittest.main()
