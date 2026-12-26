import json
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import action_transfer_guard as guard
import action_transfer_replay as replay


def constant(width, answer):
    return replay.c.Linear(np.zeros((1, width)), np.array([answer]), np.ones(1))


def policy(base=1.0, acoustic=1.0, simple=-1.0):
    return replay.Policy(
        "unit_edge",
        constant(1597, base),
        0.0,
        {"duration_strength": constant(3, simple), "acoustic": constant(304, acoustic)},
        {"acoustic": 0.0, "duration_strength": 0.0},
    )


def example():
    return next(replay.stream_events(np.array([[120] * 5 + [0] * 7], np.uint8)))[1]


class ReplayTest(unittest.TestCase):
    def test_bounded_stream_rereads_neither_audio_nor_future(self):
        a = [140] * 6 + [0] * 4 + [79, 99, 120, 200] + [60] * 7
        b = [120] * 200 + [0] * 7
        trace = np.array([[0] * 3 + [148] * 2 + [0] * 7 + a + b], np.uint8)
        events = list(replay.stream_events(trace))
        self.assertEqual(len(events), 2)
        ticks = [12 + len(a), 12 + len(a) + len(b)]
        for i, (_, event) in enumerate(events):
            self.assertLessEqual(len(event.history), replay.TRACE_FRAMES)
            self.assertEqual(event.cut_ms, ticks[i] * 32)
            keys = np.array([[0, event.cut_ms]])
            clock = event.timing[None, :]
            np.testing.assert_array_equal(
                event.strength, replay.support.trigger_strength(clock, trace, keys)[0]
            )
            short = np.frombuffer(event.history, dtype=np.uint8)[None, :]
            np.testing.assert_array_equal(
                replay.c.rhythm(trace, keys, clock),
                replay.c.rhythm(short, np.array([[0, short.shape[1] * 32]]), clock),
            )
        trace[:, ticks[0] :] = 25
        first = next(replay.stream_events(trace))[1]
        np.testing.assert_array_equal(first.timing, events[0][1].timing)
        self.assertEqual(first.history, events[0][1].history)

    def test_gate_rejects_invalid_levels_and_suppresses_short_burst(self):
        state = replay.TriggerStream()
        for bad in (-1, 201, 10.5, np.nan):
            with self.assertRaises(ValueError):
                state.feed(bad)
        self.assertEqual(state.gate.frame, 0)
        for level in [162] * 3 + [1] * 7:
            self.assertIsNone(state.feed(level))
        for level in [110, 77, 75, 71] + [0] * 6:
            self.assertIsNone(state.feed(level))
        self.assertEqual(state.feed(0).cut_ms, 21 * 32)

    def test_randomized_low_signal_and_interrupted_bursts_preserve_support_inputs(self):
        rng = np.random.default_rng(251226)
        values = []
        for _ in range(110):
            length = rng.integers(1, 340)
            values.extend(rng.choice([0, 69, 70, 99, 100, 148, 200], size=length).tolist())
            values.extend([0] * int(rng.integers(5, 12)))
        trace = np.array([values], dtype=np.uint8)
        events = list(replay.stream_events(trace))
        self.assertGreater(len(events), 50)
        clock = np.stack([event.timing for _, event in events])
        keys = np.array([[ch, event.cut_ms] for ch, event in events])
        expected = replay.support.trigger_strength(clock, trace, keys)
        np.testing.assert_array_equal(expected, np.stack([event.strength for _, event in events]))
        history = replay.c.rhythm(trace, keys, clock)
        for j, (_, event) in enumerate(events):
            tail = np.frombuffer(event.history, dtype=np.uint8)[None, :]
            fields = replay.c.rhythm(tail, np.array([[0, 32 * tail.shape[1]]]), clock[j : j + 1])
            np.testing.assert_array_equal(fields[0], history[j])

    def test_request_suppression_and_all_decision_controls(self):
        trigger = example()
        x = np.zeros((1, 120, 42), np.float32)
        units = np.zeros((1, 1280), np.float32)
        for label in (-1.0, 1.0):
            for eligible in (-1.0, 1.0):
                model = policy(label, eligible, eligible)
                ref = {"base": [label], "acoustic": [eligible], "duration_strength": [eligible]}
                for mode in replay.MODES:
                    frames = replay.Request(x, 0)
                    pool = replay.Request(units, 0)
                    answer = model.decide(trigger, frames, pool, mode)
                    self.assertEqual(replay.check(model, mode, answer, frames.asked, pool.asked, ref, 0), 0.0)
                    self.assertEqual(answer.launch, label > 0 and (mode == "base" or eligible > 0))
                    self.assertEqual(pool.asked, eligible > 0 or not mode.endswith("_first"))
                    self.assertEqual(frames.asked, eligible > 0 or mode != "duration_strength_first")
                    if mode.endswith("_post") and label < 0:
                        self.assertIsNone(answer.support_score)

    def test_failed_support_never_invokes_expensive_callback(self):
        def forbidden():
            raise AssertionError("Encoder requested")

        raw = lambda: np.zeros((120, 42), np.float32)
        action = policy(acoustic=-1.0).decide(example(), raw, forbidden)
        self.assertFalse(action.launch)
        action = policy(simple=-1.0).decide(example(), forbidden, forbidden, "duration_strength_first")
        self.assertFalse(action.launch)
        with self.assertRaises(ValueError):
            policy().decide(example(), lambda: np.array([1]), forbidden)
        with self.assertRaises(ValueError):
            policy().decide(example(), raw, lambda: np.array([np.nan]))

    def test_callbacks_are_single_use_and_drift_refuses_to_report(self):
        x = replay.Request(np.ones(2), 0)
        self.assertEqual(x(), 1.0)
        with self.assertRaises(ValueError):
            x()
        with self.assertRaisesRegex(ValueError, "diverged"):
            replay.check(policy(), "base", replay.Draft(True, 0.9, None), True, True, {"base": [1.0]}, 0)
        with self.assertRaisesRegex(ValueError, "callback"):
            replay.check(policy(), "base", replay.Draft(True, 1.0, None), True, False, {"base": [1.0]}, 0)

    def test_shared_encoder_credits_no_inference_savings(self):
        timing = {"early": np.full((4, 2), 100.0), "full": np.full((4, 2), 99.0)}
        unit = {"early": np.array([True, False, True, False]), "full": np.ones(4, bool)}
        ci = replay.intervals(["one", "one", "two", "two"])
        result = replay.compare("full", "early", timing, unit, ci, 10.0)
        self.assertEqual(result["skipped_requests"], 2)
        self.assertEqual(result["policy_saved_us"]["mean"], -1.0)
        self.assertEqual(result["shared_stream_encoder_saved_us"], 0.0)
        self.assertEqual(result["trigger_only_projected_total_saved_us"]["mean"], 4.0)
        self.assertEqual(result["break_even_incremental_unit_cost_us"], 2.0)
        self.assertAlmostEqual(replay.frozen_proxy(), 2046.2772607306572)
        for i in range(10):
            self.assertEqual(replay.order(i, 0), replay.order(i, 1)[::-1])
            self.assertEqual(set(replay.order(i, 0)), set(replay.MODES))

    def test_no_sealed_read(self):
        name = next(
            f"clip{i}_seg1_active.json"
            for i in range(200)
            if replay.fold(f"clip{i}_seg1_active.json") == "evaluation"
        )
        with (
            patch.object(replay.draft, "cache_path") as attempted,
            self.assertRaisesRegex(ValueError, "Only cached"),
        ):
            replay.clip({"clip": name})
        attempted.assert_not_called()

    def test_ledger_replay_without_labels_or_model_access(self):
        trace = np.array([[120] * 5 + [0] * 7 + [161] * 9 + [2] * 7], np.uint8)
        keys = np.array([[0, 12 * 32], [0, 28 * 32]])
        timing = np.array([e.timing for _, e in replay.stream_events(trace)])
        material = keys, timing, trace, np.zeros((2, 120, 42), np.float32), np.zeros((2, 1280), np.float32)
        row = {"audio": "synthetic", "source": "conversation"}
        ledger = {
            "all_gate_digest": replay.identifier([["synthetic", 0, t] for t in (384, 896)]),
            "tables": {
                "original": {"launched": 2},
                "acoustic": {"launched": 2},
                "duration_strength": {"launched": 0},
            },
        }
        reference = {"base": np.ones(2), "acoustic": np.ones(2), "duration_strength": -np.ones(2)}
        with ExitStack() as env:
            tmp = Path(env.enter_context(tempfile.TemporaryDirectory()))
            env.enter_context(patch.object(replay, "RESULT", tmp / "report.json"))
            env.enter_context(patch.object(replay.support, "FOLDER", tmp))
            env.enter_context(patch.object(replay.Policy, "load", return_value=policy()))
            env.enter_context(patch.object(replay, "expected_predictions", return_value=(ledger, reference)))
            env.enter_context(patch.object(replay, "clip", return_value=material))
            env.enter_context(patch.object(replay, "read_manifest", return_value={"dev": [row]}))
            env.enter_context(patch.dict(replay.SPEC, {"decisions": 2, "clips": 1}))
            env.enter_context(patch("builtins.print"))
            replay.run()
            result = json.loads(replay.RESULT.read_text())
            self.assertEqual(result["timings"]["duration_strength_first"]["unit_requests"], 0)
            self.assertEqual(result["timings"]["acoustic_eager"]["calls"], 4)
            self.assertEqual(result["gates"], 2)
            self.assertEqual(result["new_encoder_runs"], 0)
            self.assertEqual(result["max_score_error"], 0.0)
            self.assertEqual(result["paired_against_post"]["acoustic_first"]["skipped_requests"], 0)

    def test_guard_enforces_replay_only_cap(self):
        with (
            patch.object(guard, "snapshot", side_effect=[(2.7, 1), (2.7, 1)]),
            patch.object(guard, "sleep") as pause,
            patch.object(guard, "pressure", return_value=2),
            patch.object(guard.limits, "preflight", return_value=(200, 6.0)) as check,
            patch.object(guard.limits, "swap", return_value=(200, 900)),
            patch("builtins.print"),
        ):
            guard.stable_preflight(True, False, True)
            check.assert_called_once_with(6.0)
            self.assertGreater(pause.call_args.args[0], 4.7)
        with self.assertRaises(ValueError):
            guard.guard("action_transfer_replay.py", [], 60, 201)
