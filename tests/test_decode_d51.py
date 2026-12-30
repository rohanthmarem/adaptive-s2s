from __future__ import annotations

import copy
import unittest
from types import SimpleNamespace

from scripts.decode_d51 import ARMS, PANELS, SPEED, TICK, encode, protocol, read, sha, validate_manifest
from scripts.decode_d51.guard import pressure_ok
from scripts.decode_d51.instrument import HOOKS, instrument
from scripts.decode_d51.observe import Observed, owner
from scripts.decode_d51.score import native, observation, read_ort, stats, summary

PLAN = protocol()
DEV = PLAN["qualification"]
BINARY = {"stock": "f" * 64, "library": "a" * 64}
MS = 10**6


def simulated(row, arm):
    n = row["stop"] - row["start"]
    ends = [*range(TICK, n, TICK), n]
    pcm = sha(row["id"].encode())
    lane = {"arm": "worker", "origin": "capture", "completed": len(ends), "calls": [], "peak_reserved": 2,
            "joined": True, "released": True, "separate_thread": True, "pcm_sha256": pcm, "words_sha256": "a" * 64}
    trace = dict(id=row["id"], arm=arm, pcm=pcm, samples=n, lane=lane, blocks=[], updates=[], text="b" * 64,
                 words="a" * 64, count=7, status="ok", error=None, setup_ns=6 * MS, input_ns=MS,
                 turn_cpu=2000 * MS, foreground_cpu=10 * MS)
    log = [[1, 0, 0, 0, ARMS.index(arm)]]
    work = committed = prior = last = 0

    def update(at, begin, final):
        nonlocal committed, work, prior
        trace["updates"].append(dict(received=at, start=begin, end=begin + 3 * MS, cpu=MS, stop=final,
                                     lines=[["c" * 64, final]]))
        if prior != at:
            log.append([4, at, committed, work, int(final)])
            committed = work = (at - at % 512) // TICK * TICK
            log.append([5, at, committed, work, 0])
            prior = at

    for at in ends:
        due = at * 10**9 // SPEED
        trace["blocks"].append([due, due + 100, due + 2000])
        start = max(last, due + 1500)
        if arm == "staged" and (at - at % 512 - work) // TICK >= 4:
            work += 4 * TICK
            log.append([2, at, committed, work, MS])
        duration = 4 * MS
        if at - prior >= SPEED:
            duration = (65 if arm == "staged" else 105) * MS
            update(at, start + MS, False)
        last = start + duration
        lane["calls"].append([due + 1000, start, last, MS])
    trace["finish_begin"] = due + 3000
    lane.update(drain_begin_ns=due + 4000, drained_ns=last + 1)
    lane["stages"] = dict(load=[-5 * MS, -4 * MS, MS], begin=[-3 * MS, -2 * MS, MS],
                          finish=[last + 2, last + 80 * MS, MS], close=[last + 82 * MS, last + 83 * MS, MS])
    log.append([3, n, committed, work, 0])
    update(n, last + MS, True)
    log.append([6, n, committed, work, 1])
    if arm != "wheel":
        trace["native"] = log
    trace.update(recognized=last + 81 * MS, closed=last + 84 * MS)
    return trace


def panel():
    return [dict(index=i, arm=arm, status="complete", threads=1,
                 binary={"library": BINARY["stock" if arm == "wheel" else "library"], "ort": read_ort(PLAN)},
                 runs=[simulated(DEV["ordered"][idx], arm) for idx in ids])
            for i, (arm, *ids) in enumerate(DEV["workers"])]


class Frozen(unittest.TestCase):
    def test_independent_manifest_selection(self):
        self.assertEqual(validate_manifest(PLAN, read(PANELS)), DEV)
        self.assertEqual([r["meeting"] for r in DEV["ordered"]], ["ES2015b", "ES2011c", "ES2009d", "TS3005b"])

    def test_permutation_rejected(self):
        plan = copy.deepcopy(PLAN)
        plan["qualification"]["ordered"].reverse()
        with self.assertRaisesRegex(ValueError, "cohort order"):
            validate_manifest(plan, read(PANELS))

    def test_separate_d48_owners(self):
        first = owner(3840)
        second = owner(1610)
        self.assertEqual(first.push.__globals__["SIZES"], (1280, 1280, 1280))
        self.assertEqual(second.push.__globals__["SIZES"], (1280, 330))

    def test_active_and_admission_pressure(self):
        initial = {"ram": 5810, "diskpages": 2810, "out": 4}
        swap = (1024, 810, 1)
        limits = PLAN["limits"]
        self.assertTrue(pressure_ok(limits, 2560, initial, swap, initial, swap, True))
        for field in ("ram", "diskpages"):
            case = initial | {field: initial[field] - 1}
            self.assertFalse(pressure_ok(limits, 2560, initial, swap, case, swap, True))
            self.assertTrue(pressure_ok(limits, 2560, initial, swap, case, swap, False))
        for values in ((1025, 900, 1), (1023, 809, 1), (1024, 811, 2)):
            self.assertFalse(pressure_ok(limits, 2560, initial, swap, initial, values, False))
        self.assertFalse(pressure_ok(limits, 2560, initial, swap, initial | {"out": 5}, swap, True))

    def test_hooks_require_uniqueness(self):
        anchors = [before for before, _ in HOOKS]
        original = "\n".join([anchors[0], "void Transcriber::free_stream(int32_t stream_id) {", *anchors[1:], ""])
        changed = instrument(original)
        self.assertIn("chunk_index = d51_ready", changed)
        self.assertLess(changed.index("d51::frontier.ready"), changed.index("d51::frontier.commit"))
        for problem in (original + anchors[1] + "\n", original.replace(anchors[2], "")):
            with self.assertRaisesRegex(ValueError, "source boundary"):
                instrument(problem)


class Evidence(unittest.TestCase):
    def setUp(self):
        self.row = DEV["ordered"][0]
        self.trace = simulated(self.row, "staged")

    def read(self):
        return observation(self.trace, self.row, "staged")

    def test_paced_deadlines(self):
        outcome = self.read()
        self.assertEqual(outcome["deadlines"], 98)
        self.assertEqual(outcome["packets_ns"]["arrival"]["p95"], 100)
        self.assertEqual(outcome["packets_ns"]["queue"]["total"], 99 * 500)
        self.assertEqual(outcome["ns"]["eof_recognition"], 85 * MS + 1500)
        self.assertGreater(outcome["native"]["groups"], 10)

    def test_exact_refresh_and_short_endpoint(self):
        for count in (16640, 33280, 33360, 33800, 160000):
            row = self.row | {"start": 0, "stop": count}
            item = simulated(row, "staged")
            result = native(item, [*range(TICK, count, TICK), count])
            self.assertEqual(result["processed"], count // 512 * 512 // TICK * TICK)
            self.assertEqual(sum(a + b for _, a, b in result["refresh_end_staged_remaining"]), result["processed"] // TICK)

    def test_short_last_interval_counts(self):
        self.trace["lane"]["calls"][-2][2] = self.trace["blocks"][-1][0] + 100
        self.assertEqual(self.read()["missed"], [97])
        self.assertEqual(self.read()["ns"]["excess"], 100)

    def test_no_early_packet(self):
        self.trace["blocks"][0][1] = 0
        with self.assertRaisesRegex(ValueError, "causality"):
            self.read()

    def test_no_dropped_packet(self):
        self.trace["lane"]["calls"].pop()
        with self.assertRaises(ValueError):
            self.read()

    def test_no_stage_before_arrival(self):
        self.trace["native"][1][1] += 1280
        with self.assertRaisesRegex(ValueError, "native event"):
            self.read()

    def test_discard_and_reentry(self):
        fresh = self.trace["native"]
        for invalid in (fresh[:-1], fresh + fresh[:1], fresh[:-1] + [fresh[-1][:4] + [0]]):
            self.trace["native"] = invalid
            with self.assertRaises(ValueError):
                self.read()

    def test_rejected_joins(self):
        self.trace["lane"]["joined"] = False
        with self.assertRaisesRegex(ValueError, "leakage"):
            self.read()

    def test_hidden_service(self):
        self.trace["updates"][0]["end"] += 500 * MS
        with self.assertRaisesRegex(ValueError, "refresh clock"):
            self.read()

    def test_nonpositive_durations(self):
        self.trace["native"][1][-1] = 0
        with self.assertRaisesRegex(ValueError, "group duration"):
            self.read()


class Screen(unittest.TestCase):
    def test_screen_and_exposure(self):
        s = summary(PLAN, panel(), BINARY)
        self.assertTrue(s["qualified"])
        self.assertFalse(s["promotion"])
        self.assertTrue(s["asr_only"])
        self.assertEqual([r["deadlines"] for r in s["aggregate"].values()], [392] * 3)

    def test_unsupported_alignment_retained(self):
        rows = panel()
        trace = rows[2]["runs"][0]
        trace.update(status="unsupported", error="unusable_alignment", count=0)
        trace["lane"].pop("words_sha256")
        s = summary(PLAN, rows, BINARY)
        self.assertFalse(s["qualified"])
        self.assertEqual(len(s["turns"]["staged"]), 4)
        self.assertEqual(s["aggregate"]["staged"]["deadlines"], 392)

    def test_partial_and_final_mismatch(self):
        for index in (0, -1):
            workers = panel()
            workers[3]["runs"][1]["updates"][index]["lines"][0][0] = "f" * 64
            result = summary(PLAN, workers, BINARY)
            self.assertFalse(result["qualified"])
            for arm in ARMS[:2]:
                self.assertEqual(result["pairs"][arm]["mismatches"][0]["different"], ["updates"])

    def test_normalized_or_word_change(self):
        for field in ("text", "words"):
            workers = panel()
            trace = workers[2]["runs"][1]
            trace[field] = "e" * 64
            if field == "words":
                trace["lane"]["words_sha256"] = trace[field]
            self.assertFalse(summary(PLAN, workers, BINARY)["qualified"])

    def test_cpu_gate_against_each_arm(self):
        rows = panel()
        rows[1]["runs"][0]["turn_cpu"] = 100 * MS
        result = summary(PLAN, rows, BINARY)
        self.assertFalse(result["qualified"])
        self.assertTrue(result["pairs"]["wheel"]["gates"]["turn_cpu"])
        self.assertFalse(result["pairs"]["rebuilt"]["gates"]["turn_cpu"])

    def test_worst_endpoint_gate(self):
        rows = panel()
        trace = rows[2]["runs"][0]
        for key in ("closed", "recognized"):
            trace[key] += 26 * MS
        trace["lane"]["stages"]["close"][0] += 26 * MS
        trace["lane"]["stages"]["close"][1] += 26 * MS
        gates = summary(PLAN, rows, BINARY)["pairs"]["wheel"]["gates"]
        self.assertTrue(gates["median_eof"])
        self.assertFalse(gates["worst_eof"])

    def test_exposure_and_library_controls(self):
        for error in ("duplicated_worker", "unrebuilt"):
            rows = panel()
            if error == "duplicated_worker":
                rows[-1] = rows[0]
            else:
                rows[2]["binary"]["library"] = BINARY["stock"]
            with self.assertRaisesRegex(ValueError, "provenance"):
                summary(PLAN, rows, BINARY)

    def test_nearest_rank(self):
        self.assertEqual(stats(list(range(1, 21))), {"n": 20, "p50": 10.5, "p95": 19, "maximum": 20, "total": 210})


class Handoff(unittest.TestCase):
    def test_partial_stop_and_revoke(self):
        for cancel in (True, False):
            line = SimpleNamespace(text="sample", is_complete=False)
            stream = SimpleNamespace(_update_interval=1.0, update_transcription=lambda flags: SimpleNamespace(lines=[line]))
            calls = []

            def finish():
                line.is_complete = True
                stream.update_transcription()
                return SimpleNamespace(status="ok", speech=SimpleNamespace(words=(("sample", 0, 0.08),), text="sample"))

            turn = SimpleNamespace(decoder=SimpleNamespace(_stream=stream), finish=finish, cancel=lambda: calls.append("cancel"),
                                   push=lambda audio: stream.update_transcription())

            def close():
                engine.decoder = engine.active = engine.runtime = engine.head = None
                calls.append("close")

            engine = SimpleNamespace(begin=lambda: turn, decoder=SimpleNamespace(engine=SimpleNamespace(_lib=None)), close=close)
            trace = {}
            wrapped = Observed(engine, "wheel", trace)
            wrapped.begin().push(range(TICK))
            if cancel:
                wrapped.cancel()
            else:
                wrapped.finish()
            wrapped.close()
            self.assertNotIn("sample", encode(trace).decode())
            self.assertEqual(calls, ["cancel", "close"] if cancel else ["close"])
            self.assertEqual([r["stop"] for r in trace["updates"]], [False] if cancel else [False, True])
            self.assertIsNone(wrapped.decoder)

    def test_failed_rearm(self):
        class API:
            def __call__(self, *_):
                return 0

        lib = SimpleNamespace(d51_arm=API(), d51_read=API())
        engine = SimpleNamespace(decoder=SimpleNamespace(engine=SimpleNamespace(_lib=lib)))
        with self.assertRaisesRegex(ValueError, "native admission"):
            Observed(engine, "staged", {})
