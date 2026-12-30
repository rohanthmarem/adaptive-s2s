import importlib.util
import unittest

from scripts.decode_d51 import protocol as d51_protocol
from scripts.decode_d51.guard import pressure_ok
from scripts.decode_d51.score import read_ort
from scripts.decode_d52 import ARMS, protocol, select_mode
from scripts.decode_d52.build import FRONTEND, replace_frontend
from scripts.decode_d52.score import direct, summary
from scripts.decode_d52.worker import environment, take
from scripts.v6_d51_receipt import project


SPEC = importlib.util.spec_from_file_location("d51_fixture", "tests/test_decode_d51.py")
FIXTURE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FIXTURE)
PLAN = protocol()
MS = 1_000_000
BINARY = FIXTURE.BINARY


def panel():
    workers = []
    for i, (arm, *indices) in enumerate(PLAN["qualification"]["workers"]):
        mode, parked = PLAN["native"]["arms"][arm]
        binary = {"library": BINARY["stock" if arm == "wheel" else "library"], "ort": read_ort(PLAN)}
        traces = []
        for idx in indices:
            row = PLAN["qualification"]["ordered"][idx]
            trace = FIXTURE.simulated(row, mode)
            trace["variant"] = arm
            trace["frontend"] = 0 if arm == "wheel" else 2 if parked else 1
            if mode == "staged":
                trace["turn_cpu"] = (2050 if parked else 2110) * MS
                calls = trace["lane"]["calls"]
                calls[12][2] = calls[12][1] + 85 * MS
                calls[13][1] = calls[12][2] + 1
                calls[13][2] = calls[13][1] + 4 * MS
            traces.append(trace)
        workers.append(dict(index=i, arm=arm, status="complete", binary=binary, threads=1, runs=traces,
                            import_ns=100, peak_bytes=901, wall_ns=20_000 * MS, cpu_ns=5000 * MS))
    return workers


def reviewed(workers):
    return summary(PLAN, workers, BINARY)


def trial(workers, name="parked_staged"):
    return next(w["runs"][0] for w in workers if w["arm"] == name)


class Plan(unittest.TestCase):
    def test_previous_protocol_preserved(self):
        previous = d51_protocol()
        self.assertEqual(PLAN["gate"], previous["gate"])
        self.assertEqual(PLAN["qualification"]["ordered"], previous["qualification"]["ordered"])
        self.assertEqual(PLAN["limits"], previous["limits"] | {"asr": {"seconds": 210, "mib": 2560}})
        self.assertFalse(PLAN["release_enabled"])
        self.assertTrue(PLAN["native"]["no_encoder_staging"])

    def test_balanced_and_exposed(self):
        q = PLAN["qualification"]
        self.assertEqual(q["workers"], [[arm, 0, 1] for arm in ARMS] + [[arm, 2, 3] for arm in reversed(ARMS)])
        self.assertEqual(q["deadline_denominator_per_arm"], 392)
        self.assertEqual(q["samples_per_arm"], 504800)
        self.assertTrue(PLAN["source"]["exposure"]["previous_asr_panels"])

    def test_same_pressure_guard(self):
        limits = PLAN["limits"]
        cap = limits["asr"]["mib"]
        initial = [100, 810, 1]
        before = dict(ram=5810, diskpages=2810, out=123)
        self.assertTrue(pressure_ok(limits, cap, before, initial, before, initial, True))
        for change in ({"ram": 5809}, {"diskpages": 2809}, {"out": 124}):
            self.assertFalse(pressure_ok(limits, cap, before, initial, before | change, initial, True))
        for now in ([100, 809, 1], [101, 810, 1], [100, 810, 2]):
            self.assertFalse(pressure_ok(limits, cap, before, initial, before, now, False))

    def test_single_option(self):
        self.assertEqual([select_mode(arm) for arm in ARMS], [
            ("wheel", None, 0), ("rebuilt", "stock", 1), ("staged", "stock", 1),
            ("staged", "park", 2), ("rebuilt", "park", 2),
        ])
        with self.assertRaises(ValueError):
            select_mode("fast")

    def test_process_choice_and_no_overrides(self):
        env = {"one": "constant"}
        for arm, expected in zip(ARMS, (None, "stock", "stock", "park", "park"), strict=True):
            current = environment(arm, env)
            self.assertEqual(current.get("D52_FRONTEND"), expected)
            self.assertEqual(current["one"], "constant")
            self.assertIn("D52_RUNNER", current)
        self.assertEqual(env, {"one": "constant"})
        for key in ("MOONSHINE_ORT_SINGLE_THREAD", "D52_FRONTEND", "D52_RUNNER"):
            with self.assertRaises(ValueError):
                environment("staged", {key: "1"})

    def test_option_consumed_once_per_stream(self):
        class Call:
            def __init__(self, values):
                self.values = iter(values)

            def __call__(self):
                return next(self.values)

        class Library:
            def __init__(self, *values):
                self.d52_take = Call(values)

        self.assertEqual(take(object(), "wheel"), 0)
        self.assertEqual(take(Library(2, 0), "parked"), 2)
        self.assertEqual(take(Library(1, 0), "staged"), 1)
        for lib, arm in ((object(), "rebuilt"), (Library(1, 0), "wheel"), (Library(1, 0), "parked_staged"),
                         (Library(2, 2), "parked_staged"), (Library(-1, 0), "staged"), (Library(0, 0), "rebuilt")):
            with self.assertRaises(ValueError):
                take(lib, arm)

    def test_only_split_execution_session_changes(self):
        tail = "NEXT(ort_session_options, encoder_path.c_str());"
        source = '#include "ort-utils.h"\n' + FRONTEND + tail
        updated = replace_frontend(source)
        self.assertTrue(updated.endswith(tail))
        self.assertEqual(updated.count("d52::session("), 1)
        self.assertEqual(updated.count("options, frontend_model_path.c_str()"), 1)
        self.assertEqual(updated.count("load_frontend_split_weights_from_path("), 1)
        self.assertNotIn("frontend_path.c_str()", updated)
        self.assertIn("if (!split_frontend) return 1;", updated)
        self.assertNotIn("SetIntraOpNumThreads", updated)

    def test_fail_closed_on_patch_drift(self):
        header = '#include "ort-utils.h"\n'
        for text in (header, FRONTEND, header + 2 * FRONTEND, header * 2 + FRONTEND,
                     header + FRONTEND.replace("frontend_model_path", "other")):
            with self.assertRaises(ValueError):
                replace_frontend(text)


class Factorial(unittest.TestCase):
    def test_all_arms_and_interaction(self):
        screen = reviewed(panel())
        self.assertTrue(screen["qualified"])
        self.assertEqual(set(screen["pairs"]), set(ARMS) - {"parked_staged"})
        self.assertEqual(screen["interaction_ns"]["turn_cpu"], [-60 * MS] * 4)
        self.assertEqual(screen["interaction_ns"]["excess"], [0] * 4)
        self.assertEqual(screen["pairs"]["staged"]["delta_ns"]["turn_cpu"], [-60 * MS] * 4)
        self.assertEqual(len(screen["descriptive"]), 3)
        self.assertTrue(project(screen)["qualified"])

    def test_losing_total_cpu_keeps_all_costs(self):
        workers = panel()
        trial(workers)["turn_cpu"] += 800 * MS
        screen = reviewed(workers)
        self.assertFalse(screen["qualified"])
        self.assertEqual(screen["aggregate"]["parked_staged"]["ns"]["turn_cpu"]["total"], 9000 * MS)
        self.assertEqual(project(screen)["comparisons"]["rebuilt"]["failed"], ["turn_cpu"])

    def test_staged_requires_strict_cpu_improvement(self):
        workers = panel()
        trial(workers)["turn_cpu"] += 240 * MS
        screen = reviewed(workers)
        self.assertFalse(screen["qualified"])
        self.assertFalse(screen["pairs"]["staged"]["gates"]["turn_cpu"])
        self.assertTrue(screen["pairs"]["wheel"]["passed"])
        self.assertEqual(project(screen)["comparisons"]["staged"]["failed"], ["turn_cpu"])

    def test_direct_is_inconclusive_without_a_missed_deadline(self):
        rows = reviewed(panel())["turns"]["staged"]
        for row in rows:
            row["misses"] = row["ns"]["excess"] = 0
        gates = direct(rows, rows, PLAN["gate"])["gates"]
        self.assertFalse(gates["misses"])
        self.assertFalse(gates["excess"])
        self.assertNotIn("paired", gates)

    def test_park_only_is_required(self):
        workers = panel()
        trial(workers, "parked")["turn_cpu"] = 400 * MS
        screen = reviewed(workers)
        self.assertFalse(screen["qualified"])
        self.assertEqual(project(screen)["comparisons"]["parked"]["failed"], ["turn_cpu"])
        self.assertTrue(screen["pairs"]["staged"]["passed"])

    def test_staged_miss_regression(self):
        workers = panel()
        calls = trial(workers)["lane"]["calls"]
        calls[25][2] = calls[25][1] + 81 * MS
        calls[26][1] = calls[25][2] + 1
        calls[26][2] = calls[26][1] + 4 * MS
        report = project(reviewed(workers))
        self.assertFalse(report["qualified"])
        self.assertEqual(report["comparisons"]["staged"]["failed"], ["excess", "misses"])

    def test_staged_excess_regression_without_changed_count(self):
        workers = panel()
        calls = trial(workers)["lane"]["calls"]
        calls[12][2] += 1
        report = project(reviewed(workers))
        self.assertEqual(report["comparisons"]["staged"]["failed"], ["excess"])

    def test_endpoint_worst_independent_of_median(self):
        workers = panel()
        trace = trial(workers)
        for key in ("recognized", "closed"):
            trace[key] += 26 * MS
        for i in (0, 1):
            trace["lane"]["stages"]["close"][i] += 26 * MS
        report = project(reviewed(workers))
        self.assertEqual(report["comparisons"]["staged"]["failed"], ["worst_eof"])

    def test_inconsistent_update_retained_as_negative(self):
        workers = panel()
        trial(workers)["updates"][0]["lines"][0][0] = "9" * 64
        report = project(reviewed(workers))
        self.assertFalse(report["qualified"])
        self.assertTrue(all(v["failed"] == ["identity"] for v in report["comparisons"].values()))
        self.assertEqual(report["arms"]["parked_staged"]["deadlines"], 392)

    def test_arm_roundtrip_and_provenance(self):
        for arm in ARMS:
            workers = panel()
            trial(workers, arm)["frontend"] = (trial(workers, arm)["frontend"] + 1) % 3
            with self.assertRaises(ValueError):
                reviewed(workers)

    def test_variant_cannot_impersonate_another_treatment(self):
        workers = panel()
        trial(workers)["variant"] = "staged"
        with self.assertRaises(ValueError):
            reviewed(workers)

    def test_missing_worker_wrong_library_and_hidden_lane(self):
        for reason in ("missing", "library", "hidden", "wrong mode", "leak"):
            workers = panel()
            if reason == "missing":
                workers.pop()
            elif reason == "library":
                workers[1]["binary"]["library"] = BINARY["stock"]
            elif reason == "hidden":
                trial(workers)["lane"]["calls"].pop()
            elif reason == "wrong mode":
                trial(workers)["arm"] = "rebuilt"
            else:
                trial(workers)["lane"]["joined"] = False
            with self.assertRaises(ValueError):
                reviewed(workers)
