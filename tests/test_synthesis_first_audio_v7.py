from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from threading import get_native_id
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from inkling_duplex.speech import PhraseSynthesis
from inkling_duplex.synthesis_worker import warmed_synthesis

PCM = np.full(24001, 0.125, dtype=np.float32)
PCM[:768] = 0.0


class Voice:
    def __init__(self):
        self.voice = "af_heart"
        self.speed = 1.0
        self.tts = SimpleNamespace(engine_speed=lambda value, name: value)
        self._ready = False
        self.calls = []
        self.broken = None
        self.cancels = 0

    def warm(self):
        if self._ready:
            return
        self.synthesize("Ready.")
        self._ready = True

    def synthesize(self, text, style=None):
        self.calls.append((get_native_id(), text, style))
        if text == self.broken:
            raise RuntimeError("Synthetic voice failure")
        return PCM.copy()

    def cancel(self):
        self.cancels += 1


class WarmWorkerTests(TestCase):
    def test_one_actual_warmup_and_all_phrases_run_on_the_persistent_worker(self):
        voice = Voice()
        style = SimpleNamespace(speed=1.06)
        delivered = []
        with warmed_synthesis(voice) as worker:
            self.assertNotEqual(worker.thread_id, get_native_id())
            self.assertEqual(voice.calls, [(worker.thread_id, "Ready.", None)])
            self.assertTrue(voice._ready)
            pipeline = PhraseSynthesis(
                worker.pool, lambda text: voice.synthesize(text, style),
                lambda text, audio: delivered.append((text, audio.tobytes())), lambda: True, voice.cancel,
            )
            for text in ("One short phrase.", "Another sentence."):
                self.assertTrue(pipeline.submit(text))
            pipeline.finish()
            self.assertEqual({thread for thread, _, _ in voice.calls}, {worker.thread_id})
            self.assertEqual([s for _, _, s in voice.calls], [None, style, style])
            self.assertEqual(delivered, [(text, PCM.tobytes()) for _, text, _ in voice.calls[1:]])
        with self.assertRaises(RuntimeError):
            worker.pool.submit(get_native_id)
        self.assertEqual(len(voice.calls), 3)

    def test_failed_warmup_is_not_interactive_and_cannot_be_reclassified(self):
        voice = Voice()
        voice.broken = "Ready."
        with self.assertRaisesRegex(RuntimeError, "Synthetic voice failure"):
            with warmed_synthesis(voice):
                self.fail("Published a broken worker")
        self.assertFalse(voice._ready)
        self.assertEqual(len(voice.calls), 1)

    def test_warm_returns_without_samples_cannot_count_as_ready(self):
        class Empty(Voice):
            def warm(self):
                return None

        with self.assertRaises(RuntimeError):
            with warmed_synthesis(Empty()):
                self.fail("Missing warmup waveform")

    def test_already_warm_main_thread_cannot_masquerade_as_same_worker(self):
        voice = Voice()
        voice.warm()
        with self.assertRaises(ValueError):
            with warmed_synthesis(voice):
                self.fail("Silently reused a main-thread warmup")
        self.assertEqual(voice.calls, [(get_native_id(), "Ready.", None)])

    def test_lifecycle_controls_have_one_identical_warmup_and_no_prefetch(self):
        from scripts.synthesis_first_audio_v7.render import check_thread
        from scripts.synthesis_first_audio_v7.session import prepare

        for arm in "LPW":
            voice = Voice()
            with prepare(voice, arm) as worker:
                self.assertEqual([text for _, text, _ in voice.calls], ["Ready."])
                self.assertEqual(voice.calls[0][0], worker.warm_thread)
                self.assertEqual(worker.warm_thread == get_native_id(), arm != "W")
                self.assertEqual(worker.started_thread is None, arm == "L")
                actual = worker.pool.submit(get_native_id).result(timeout=1)
                check_thread(worker, arm, actual)
                with self.assertRaises(ValueError):
                    check_thread(worker, arm, get_native_id())
                self.assertEqual(worker.warm_thread == actual, arm == "W")
                if arm != "L":
                    self.assertEqual(actual, worker.started_thread)
            self.assertEqual(len(voice.calls), 1)

    def test_invalid_preparation_strategy_cannot_run_any_warmup(self):
        from scripts.synthesis_first_audio_v7.session import prepare

        voice = Voice()
        with self.assertRaises(ValueError):
            with prepare(voice, "unknown"):
                self.fail("Unknown preparation method")
        self.assertEqual(voice.calls, [])


class ScheduleTests(TestCase):
    def test_every_first_position_and_every_successor_is_matched(self):
        from scripts.synthesis_first_audio_v7.study import FIXTURES, starts, turns

        schedule = list(starts())
        self.assertEqual(len(schedule), 72)
        self.assertEqual(len({s["id"] for s in schedule}), 72)
        for backend in "AC":
            subset = [s for s in schedule if s["backend"] == backend]
            for group in range(12):
                cohort = [s for s in subset if s["group"] == group]
                self.assertEqual({s["arm"] for s in cohort}, set("LPW"))
                signatures = {tuple((r["case"], r["phase_ms"], r["idle_ticks"]) for r in turns(s)) for s in cohort}
                self.assertEqual(len(signatures), 1)
                first, middle, other, last = signatures.pop()
                self.assertEqual(first[0], last[0])
                self.assertEqual(len({first[0], middle[0], other[0]}), 3)
                self.assertEqual(len({FIXTURES[x[0]][1] for x in (first, middle, other)}), 1)
            for arm in "LPW":
                self.assertEqual([s["arm"] for s in subset][::3].count(arm), 4)
                for pos in range(4):
                    cases = [list(turns(s))[pos]["case"] for s in subset if s["arm"] == arm]
                    self.assertEqual(sorted(cases), list(range(12)))

    def test_unmatched_or_reordered_measurements_fail_before_scoring(self):
        from scripts.synthesis_first_audio_v7.score import verify_rows
        from scripts.synthesis_first_audio_v7.study import starts, turns

        jobs = [r for s in starts() for r in turns(s)]
        self.assertEqual(len(jobs), 288)
        verify_rows(jobs)
        for invalid in (jobs[1:], jobs[:-1], jobs[::-1], [jobs[1]] + jobs[1:]):
            with self.assertRaises(ValueError):
                verify_rows(invalid)

    def test_first_request_and_steady_costs_are_independent(self):
        from scripts.synthesis_first_audio_v7.score import criteria

        record = dict(first_delta_ms=-110.0, interval=[-120, -85], first_p95_ratio=0.66,
                      first_misses=0, steady_misses=0, steady_mean=1.0, steady_tail=1.0,
                      steady_cpu=1.0, steady_render=1.0)
        self.assertTrue(all(criteria(**record).values()))
        for key, bad in dict(first_delta_ms=-31.0, interval=[-120, 0], first_p95_ratio=1.001,
                             first_misses=1, steady_misses=1, steady_mean=1.001, steady_tail=1.001,
                             steady_cpu=1.001, steady_render=1.001).items():
            self.assertFalse(all(criteria(**(record | {key: bad})).values()), key)

    def test_apparent_first_gain_cannot_hide_expensive_setup_or_a_failed_steady_p95(self):
        from scripts.synthesis_first_audio_v7.score import compare
        from scripts.synthesis_first_audio_v7.study import starts, turns

        rows = []
        for worker in starts():
            for job in turns(worker):
                first = job["position"] == 0
                candidate = job["arm"] == "W"
                setup = 1400 if candidate else 900
                active = (250 if candidate else 450) if first else 310
                if not first and candidate and job["group"] == 2:
                    active = 500
                rows.append(job | dict(
                    setup_ms=setup, setup_cpu_ms=setup, warm_ms=400, idle_ms=500, cold_ms=setup + 500 + active,
                    cold_cpu_ms=setup + active, cold_render_ms=setup + 470 + active, first_ready_ms=active - 32,
                    first_transfer_ms=active - 16, first_nonquiet_ms=active, render_ms=active - 30, cpu_ms=350,
                    queue_ms=1, synthesis_ms=active - 33,
                    missed_ticks=0 if candidate or not first else 2, idle_missed_ticks=0, max_late_ms=1,
                ))
        result = compare(rows, "pooled", "W", "L")
        self.assertEqual(result["first"]["first_nonquiet_ms"]["trial"]["n"], 24)
        self.assertEqual(result["steady"]["first_nonquiet_ms"]["trial"]["n"], 72)
        self.assertEqual(result["first"]["first_nonquiet_ms"]["mean_delta_ms"], -200)
        self.assertEqual(result["startup"]["cold_ms"]["mean_delta_ms"], 300)
        self.assertEqual(result["first_interval_ms"], [-200, -200])
        self.assertEqual(result["steady_intervals_ms"]["cpu_ms"], [0, 0])
        self.assertEqual(result["startup_intervals_ms"]["cold_ms"], [300, 300])
        self.assertFalse(result["criteria"]["steady_tail"])
        self.assertFalse(result["passed"])

    def test_source_registration_includes_real_loop_and_reusable_helper(self):
        from scripts.synthesis_first_audio_v7.study import seal

        lock = seal()
        self.assertEqual(lock["rows"], 288)
        hashes = lock["sources"]
        for path in ("src/inkling_duplex/synthesis_worker.py", "src/inkling_duplex/live.py",
                     "scripts/v6_audio_call.py", "scripts/synthesis_first_audio_v7/render.py",
                     "src/inkling_duplex/handoff.py", "src/adaptive_s2s/tts.py"):
            self.assertEqual(len(hashes[path]), 64)

    def test_changed_audio_worker_or_recovery_invalidates_the_readout(self):
        from scripts.synthesis_first_audio_v7.score import audit
        from scripts.synthesis_first_audio_v7.study import PLAN, starts, turns

        reference = []
        workers = []
        rows = []
        for worker in starts():
            events = [
                dict(mode=mode, verified=True, in_c_run=True, muted=True, stale=0, recovered=True,
                     call_ms=0.1, released_ms=1.5) for mode in PLAN["cancellation"]["modes"]
            ] if not worker["group"] else []
            workers.append(worker | dict(
                thread=2, main_thread=1, warm_thread=2 if worker["arm"] == "W" else 1,
                started_thread=None if worker["arm"] == "L" else 2, interruptions=events, completed=4,
            ))
            for job in turns(worker):
                signal = dict(voice="test", kind="test", style_speed=None, engine_speed=1.0, samples=1000,
                              sha256=f"{job['backend']}-{job['case']}")
                reference.append(signal | dict(case=job["case"], arm=worker["backend"], repeat=0))
                rows.append(job | signal | dict(
                    thread=2, queue_ms=0.1, render_ms=6, cpu_ms=9, first_ready_ms=6,
                    first_transfer_ms=9, first_nonquiet_ms=41, setup_ms=100, cold_ms=200, stalls=0,
                ))
        self.assertTrue(all(audit(rows, workers, reference)["checks"].values()))
        workers[0]["interruptions"][0]["recovered"] = False
        rows[2]["sha256"] = "replaced"
        rows[3]["thread"] = 42
        changed = audit(rows, workers, reference)
        self.assertEqual(changed["matched"], 287)
        self.assertEqual(changed["verified"], 17)
        self.assertEqual(changed["wrong_threads"], [[0, 3]])
        for key in ("same_worker", "native_cancellations", "pcm_and_speed"):
            self.assertFalse(changed["checks"][key])


class PacingTests(TestCase):
    def test_late_ticks_move_to_next_deadline_without_dropping_future_requests(self):
        from scripts.synthesis_first_audio_v7.loop import advance

        period = 32_000_000
        for ms, missed in ((0, 0), (31.999, 0), (32, 1), (65, 2), (160, 5)):
            due = 123456789
            deadline, skipped = advance(due, due + round(ms * 1e6))
            self.assertEqual(skipped, missed)
            self.assertEqual(deadline, due + (1 + missed) * period)

    def test_validated_audio_waits_for_a_nonquiet_callback_and_survives_a_second_request(self):
        from scripts.synthesis_first_audio_v7.loop import Loop
        from scripts.synthesis_first_audio_v7.session import prepare
        from scripts.synthesis_first_audio_v7.study import FIXTURES, starts, turns

        voice = Voice()
        block = next(s for s in starts() if s["arm"] == "W" and s["group"] == 1)
        jobs = list(turns(block))[:2]
        with prepare(voice, "W") as worker, Loop(voice, worker.pool) as loop:
            self.assertEqual(len(voice.calls), 1)
            results = [loop.run(job | {"idle_ticks": 2}) for job in jobs]
            for job, row in zip(jobs, results, strict=True):
                self.assertEqual(row["thread"], worker.warm_thread)
                self.assertEqual(row["sha256"], sha256(PCM.tobytes()).hexdigest())
                self.assertEqual(row["samples"], len(PCM))
                self.assertEqual(row["stalls"], 0)
                self.assertLessEqual(row["first_ready_ms"], row["first_transfer_ms"])
                self.assertLess(row["first_transfer_ms"], row["first_nonquiet_ms"])
                self.assertGreater(row["render_ms"], 0)
                self.assertGreater(row["idle_ms"], 0)
                self.assertEqual(row["style_speed"], FIXTURES[job["case"]][2])
        self.assertEqual([text for _, text, _ in voice.calls], ["Ready.", *[FIXTURES[r["case"]][3] for r in jobs]])

    def test_renderer_exception_is_immediate_and_retains_the_failed_call(self):
        from scripts.synthesis_first_audio_v7.loop import Loop
        from scripts.synthesis_first_audio_v7.study import FIXTURES, starts, turns

        voice = Voice()
        job = next(turns(next(starts())))
        voice.broken = FIXTURES[job["case"]][3]
        with ThreadPoolExecutor(1) as pool, Loop(voice, pool) as loop:
            with self.assertRaisesRegex(RuntimeError, "Synthetic voice failure"):
                loop.run(job | {"idle_ticks": 1})
        self.assertEqual(len(voice.calls), 1)
