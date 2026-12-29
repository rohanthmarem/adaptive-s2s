import copy
import math
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event, get_native_id
from types import SimpleNamespace

import numpy as np

from inkling_duplex.endpoint_audio import EndpointAudio
from inkling_duplex.speech import PhraseSynthesis, _speech_current
from scripts import decode_d20_benchmark as bench
from scripts.decode_d20 import check_route, complete_voice


class FakeVoice:
    def __init__(self):
        self._ready = False
        self.calls = []
        self.log = []
        self.entered = Event()
        self.resume = Event()
        self.payload = np.array([0, 0, 0.25, -0.5, 0], dtype=np.float32)

    def warm(self):
        if not self._ready:
            self.synthesize("Ready.")
            self._ready = True

    def synthesize(self, text, style=None):
        self.calls.append(get_native_id())
        self.log.append((text, style))
        if text == "Pause.":
            self.entered.set()
            if not self.resume.wait(2):
                raise TimeoutError("Cancel never arrived")
        if text == "Fail.":
            raise RuntimeError("renderer failed")
        return self.payload.copy()

    def cancel(self):
        self.log.append("cancel")
        self.resume.set()


def request():
    return EndpointAudio.capture(np.zeros(1280, np.float32), "Hello", [])


class CompleteVoiceTests(unittest.TestCase):
    def setUp(self):
        self.raw = FakeVoice()

    def voice(self, owner=True):
        return complete_voice(self.raw, lambda: self.raw.log.append("invalidate"), owner=owner)

    def test_owner_warms_once_and_renders_whole_reply(self):
        style = object()
        with self.voice() as voice:
            voice.warm()
            samples = voice.synthesize("Yes. Let's go.", style)
            self.assertEqual(self.raw.log, [("Ready.", None), ("Yes. Let's go.", style)])
            self.assertEqual(len(set(self.raw.calls)), 1)
            self.assertNotIn(get_native_id(), self.raw.calls)
            self.assertEqual(samples.tobytes(), self.raw.payload.tobytes())
        self.assertNotIn("invalidate", self.raw.log)
        with self.assertRaises(RuntimeError):
            voice.synthesize("Too late.")

    def test_requires_fresh_voice(self):
        self.raw.warm()
        with self.assertRaises(ValueError), self.voice():
            self.fail()

    def test_disallows_ambiguous_arm(self):
        with self.assertRaises(ValueError), self.voice(owner="B"):
            self.fail()

    def test_cancel_clears_history_then_releases_running_synthesis(self):
        with self.voice() as voice, ThreadPoolExecutor(1) as pool:
            pending = pool.submit(voice.synthesize, "Pause.")
            self.assertTrue(self.raw.entered.wait(2))
            voice.cancel()
            self.assertEqual(self.raw.log[-2:], ["invalidate", "cancel"])
            self.assertEqual(pending.result(timeout=2).size, 0)
            self.assertEqual(voice.synthesize("Recovered.").tobytes(), self.raw.payload.tobytes())

    def test_current_context_reaches_render_owner(self):
        with self.voice() as voice:
            token = _speech_current.set(lambda: False)
            try:
                self.assertEqual(voice.synthesize("Stale.").size, 0)
            finally:
                _speech_current.reset(token)
            self.assertEqual(self.raw.log, [("Ready.", None)])

    def test_invalidation_error_still_cancels(self):
        def broken():
            raise RuntimeError("history")

        with complete_voice(self.raw, broken, owner=True) as voice:
            with self.assertRaisesRegex(RuntimeError, "history"):
                voice.cancel()
            self.assertEqual(self.raw.log[-1], "cancel")

    def test_revocation_during_render_and_queued_reply_publish_nothing(self):
        live = Event()
        live.set()
        sent = []
        with self.voice() as voice, ThreadPoolExecutor(1) as pool:
            speech = PhraseSynthesis(
                pool, voice.synthesize, lambda text, pcm: sent.append(text), live.is_set, voice.cancel
            )
            speech.submit("Pause.")
            self.assertTrue(self.raw.entered.wait(2))
            speech.submit("Queued.")
            live.clear()
            voice.cancel()
            speech.finish()
            self.assertFalse(sent)
            self.assertNotIn(("Queued.", None), self.raw.log)

    def test_abstained_and_superseded_replies_do_not_start(self):
        with self.voice() as voice:
            request().deliver(lambda *_: None, lambda: True, voice.synthesize)
            request().deliver(lambda *_: "Stale.", lambda: False, voice.synthesize)
            self.assertEqual(self.raw.log, [("Ready.", None)])

    def test_render_error_propagates(self):
        with self.voice() as voice, self.assertRaisesRegex(RuntimeError, "renderer failed"):
            voice.synthesize("Fail.")


class RouteTests(unittest.TestCase):
    def setUp(self):
        self.source = object()
        self.args = SimpleNamespace(
            encoder="native-wide", control="audio", backend="mlx", asr="stream", replay=False,
        )
        responder = SimpleNamespace(
            weights=SimpleNamespace(name="native-wide"), source=self.source, control="audio", backend="mlx"
        )
        self.agent = SimpleNamespace(complete=responder, invalidate=lambda: None)

    def test_both_native_routes(self):
        for mode in ("native-wide", "native-gated"):
            self.agent.complete.weights.name = self.args.encoder = mode
            check_route(self.args, self.agent, self.source)

    def test_replay_requires_unshared_encoder(self):
        self.args.replay = True
        check_route(self.args, self.agent, None)
        with self.assertRaises(ValueError):
            check_route(self.args, self.agent, self.source)

    def test_wrong_or_missing_source(self):
        for foreign in (None, object()):
            with self.assertRaises(ValueError):
                check_route(self.args, self.agent, foreign)

    def test_route_changes_are_rejected(self):
        for key, value in (("control", "text"), ("encoder", "listener"), ("backend", "folded"), ("asr", "batch")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                override = SimpleNamespace(**(vars(self.args) | {key: value}))
                check_route(override, self.agent, self.source)

    def test_mismatched_loaded_agent_is_rejected(self):
        for key, value in (("control", "zero"), ("backend", "folded"), ("weights", SimpleNamespace(name="listener"))):
            responder = SimpleNamespace(**(vars(self.agent.complete) | {key: value}))
            agent = SimpleNamespace(complete=responder, invalidate=self.agent.invalidate)
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_route(self.args, agent, self.source)


def sample_worker(pair, arm):
    sessions = []
    for phase in bench.PHASES:
        ready = 400 if arm == "A" else 200
        startup = 800 if arm == "B" or phase == "fresh" else 600
        turns = []
        total = startup
        for pos, index in enumerate(bench.schedule(pair, phase)):
            elapsed = ready if not pos else 200
            total += elapsed + 2
            turns.append({
                "index": index, "ready_ms": elapsed, "cpu_ms": 250, "from_start_ms": total,
                "pcm": {"frames": 72000, "onset": 240, "last": 69000, "sha256": f"{index:064x}"},
            })
        sessions.append({
            "phase": phase, "turns": turns, "startup_ms": startup, "session_wall_ms": total + 2,
            "session_cpu_ms": 1400, "threads": 6, "same_thread": arm == "B",
        })
    return {
        "pair": pair, "arm": arm, "sessions": sessions, "worker_ms": 3900, "worker_cpu_ms": 3000,
        "launch_ms": 200, "peak_mib": 600,
    }


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.jobs = [sample_worker(*job) for job in bench.JOBS]

    def test_real_scheduler_with_fake_renderer(self):
        results = [
            bench.session(1, arm, "fresh", FakeVoice, request(), lambda: 3)
            for arm in "AB"
        ]
        self.assertEqual([x["same_thread"] for x in results], [False, True])
        self.assertEqual([len(x["turns"]) for x in results], [3, 3])
        for a, b in zip(*[block["turns"] for block in results], strict=True):
            self.assertEqual(a["pcm"], b["pcm"])
            self.assertEqual((a["pcm"]["onset"], a["pcm"]["last"]), (2, 3))

    def test_first_and_steady_exposures_balance(self):
        self.assertEqual(bench.ORDER.count("AB"), bench.ORDER.count("BA"))
        for phase in bench.PHASES:
            schedule = [bench.schedule(i, phase) for i in range(len(bench.TEXTS))]
            for position in zip(*schedule, strict=True):
                self.assertEqual(sorted(position), list(range(12)))
        for i in range(12):
            indices = [t for phase in bench.PHASES for t in bench.schedule(i, phase)]
            self.assertEqual(len(set(indices)), 6)

    def test_nonquiet_and_reopen_clocks(self):
        result = bench.score(self.jobs)
        self.assertTrue(result["screen_pass"])
        self.assertFalse(result["promotion"])
        self.assertEqual(result["paired_turns"], 72)
        stats = result["metrics"]
        self.assertEqual(stats["first_delta_mean_ci95_ms"], [-200, -200])
        self.assertEqual(stats["fresh"]["first"]["nonquiet_ms"]["owner"]["mean"], 210)
        self.assertEqual(stats["fresh"]["steady"]["nonquiet_ms"]["n"], 24)
        self.assertEqual(stats["reopened"]["open_to_nonquiet_ms"]["delta"]["mean"], 0)
        self.assertEqual(stats["launch_to_nonquiet_ms"]["delta"]["mean"], -200)

    def test_missing_or_repeated_job(self):
        with self.assertRaises(ValueError):
            bench.score(self.jobs[:-1])
        self.jobs[-1] = self.jobs[-2]
        with self.assertRaises(ValueError):
            bench.score(self.jobs)

    def test_no_gain_with_equal_onsets_and_pcm_fails(self):
        for job in self.jobs:
            if job["arm"] == "A":
                job["sessions"][0]["turns"][0]["ready_ms"] = 200
        result = bench.score(self.jobs)
        self.assertFalse(result["checks"]["first_gain"])
        self.assertFalse(result["checks"]["first_upper_bound"])
        self.assertFalse(result["screen_pass"])

    def test_mutated_pcm_on_final_turn(self):
        for key, bad in (("onset", 241), ("last", 70000), ("frames", 72001), ("sha256", "1" * 64)):
            records = copy.deepcopy(self.jobs)
            records[-1]["sessions"][-1]["turns"][-1]["pcm"][key] = bad
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "PCM mismatch"):
                bench.score(records)

    def test_clocks_must_be_finite_and_causal(self):
        for key, bad in (("ready_ms", math.nan), ("cpu_ms", -1), ("from_start_ms", 20)):
            job = copy.deepcopy(self.jobs[0])
            job["sessions"][0]["turns"][0][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                bench.validate(bench.JOBS[0], job)

    def test_steady_tail_regression_blocks_gain(self):
        block = self.jobs[1]["sessions"][0]
        for turn in block["turns"][1:]:
            turn["cpu_ms"] = 300
        self.assertFalse(bench.score(self.jobs)["screen_pass"])

    def test_nonfinite_or_empty_audio_is_invalid(self):
        for samples in ([0, 0], [], [0, math.inf], [math.nan, 1], [[1.0]]):
            with self.assertRaises(ValueError):
                bench.fingerprint(np.array(samples, dtype=np.float32))

    def test_perfect_pcm_cannot_mask_startup_cost(self):
        self.jobs[1]["launch_ms"] = 3000
        self.jobs[1]["worker_ms"] += 2800
        self.assertFalse(bench.score(self.jobs)["checks"]["launch"])
