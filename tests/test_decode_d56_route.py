from __future__ import annotations

import copy
import unittest
from types import SimpleNamespace

from scripts.decode_d49_seal import fixture_grid, operations
from scripts.decode_d56 import contract
from scripts.decode_d56.guard import admitted, validate
from scripts.decode_d56.native import check_cases, check_route, routed_voice


def pair(shape):
    channels, taps, spacing, n = shape
    parts = (n + 383) // 384
    snake = [channels, n, 0, 0, channels, 1, n, 5, 7, 12, 9, 6]
    helper = [1, min(n - 384, 384) * channels, 4, 7, 12, 8, 5] if parts > 1 else [0, 0, 0, 0, 9, 9, 0]
    return [snake, [channels, n, taps, spacing, parts, *helper]]


def cases():
    result = []
    for i, shape in enumerate(fixture_grid()):
        reference = [f"{i * 2 + j:064x}" for j in (1, 2)]
        routes = [dict(scope=[flag, 1, 1], ops=pair(shape) if flag else [], outputs=reference.copy())
                  for flag in (0, 1, 0)]
        result.append(dict(shape=shape, control=reference, control_ops=[], finite=True, unchanged=True, routes=routes))
    return result


class NativeTest(unittest.TestCase):
    def test_twenty_shapes_three_routes_same_candidate_session(self):
        self.assertEqual(check_cases(cases()), 120)

    def test_wrong_library_or_serial_helper_activity_is_fatal(self):
        for index in (0, 2):
            items = cases()
            items[0]["routes"][index]["ops"] = items[0]["routes"][1]["ops"]
            with self.assertRaises(ValueError):
                check_cases(items)

    def test_mismatch_after_preview_must_not_disappear(self):
        for i in (0, 1, 2):
            items = cases()
            items[-1]["routes"][i]["outputs"][0] = "f" * 64
            with self.subTest(i=i), self.assertRaises(ValueError):
                check_cases(items)

    def test_requires_switch_order_and_both_op_classes(self):
        for value in ([0, 1, 1], [1, 1, 0], [1, 1, 2], [True, 1, 1]):
            entries = cases()
            entries[2]["routes"][1]["scope"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                check_cases(entries)

    def test_invalid_fixture_grid_or_inputs(self):
        for key, value in (("unchanged", False), ("shape", [256, 11, 3, 2]),
                           ("finite", False), ("control_ops", [[1]]), ("routes", [])):
            entries = cases()
            entries[0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_cases(entries)

    def test_shape_swapped_but_same_count(self):
        entries = cases()
        entries[0]["routes"][1]["ops"] = entries[1]["routes"][1]["ops"]
        with self.assertRaises(ValueError):
            check_cases(entries)

    def test_fixture_operator_order_is_part_of_parity(self):
        entries = cases()
        entries[-1]["routes"][1]["ops"].reverse()
        with self.assertRaises(ValueError):
            check_cases(entries)

    def test_full_preview_only(self):
        ops = pair([128, 11, 5, 768]) * 48
        self.assertEqual(check_route("tiles", 0, [1, 48, 48], ops), operations(ops))
        for i in (-1, 1, 2, 3):
            self.assertEqual(check_route("tiles", i, [0, 48, 48], []), operations([], 0))
            with self.assertRaises(ValueError):
                check_route("tiles", i, [1, 48, 48], ops)
        for i in (-1, 0, 1, 2, 3):
            self.assertEqual(check_route("control", i, None, []), operations([], 0))
            with self.assertRaises(ValueError):
                check_route("control", i, [0, 48, 48], [])

    def test_reject_empty_preview_and_helper_leak_to_tail(self):
        ops = pair([128, 11, 5, 768]) * 48
        for index, scope, data in ((0, [0, 48, 48], []), (0, [1, 48, 48], []),
                                   (2, [0, 48, 48], ops), (1, [0, 48, 1], []),
                                   (0, None, []), (4, [0, 48, 48], [])):
            with self.subTest(index=index), self.assertRaises(ValueError):
                check_route("tiles", index, scope, data)


class Meter:
    def __init__(self):
        self.entered = []
        self.current = None

    def begin(self, tiled):
        if self.current is not None:
            raise ValueError("nested")
        self.current = tiled
        self.entered.append(tiled)

    def end(self):
        result = [int(self.current), 48, 48]
        self.current = None
        return result

    def read(self):
        return []


class Voice:
    def synthesize(self, text):
        if text == "fail":
            raise RuntimeError
        return text

    def render(self, work):
        self.synthesize(work.text)


def work(preview, text="preview"):
    return SimpleNamespace(preview=preview, text=text, aborted=SimpleNamespace(is_set=lambda: False),
                           calls=[], cpu=4, start=2, end=8)


class RoutingTest(unittest.TestCase):
    def setUp(self):
        self.meter = Meter()
        self.trace = {"jobs": [], "variant": "tiles"}
        self.voice = routed_voice(Voice, self.meter, self.trace)()

    def test_warm_head_and_three_tails(self):
        self.assertEqual(self.voice.synthesize("warm"), "warm")
        for preview in (True, False, False, False):
            self.voice.render(work(preview))
        self.assertEqual(self.meter.entered, [False, True, False, False, False])
        self.assertEqual(self.trace["warm_scope"], [0, 48, 48])
        self.assertEqual([j["scope"][0] for j in self.trace["jobs"]], [1, 0, 0, 0])

    def test_control_never_arms_meter(self):
        self.trace["variant"] = "control"
        self.voice.synthesize("warm")
        self.voice.render(work(True))
        self.assertEqual(self.meter.entered, [])
        self.assertIsNone(self.trace["jobs"][0]["scope"])

    def test_never_accept_second_preview(self):
        self.voice.synthesize("warm")
        self.voice.render(work(True))
        with self.assertRaises(ValueError):
            self.voice.render(work(True))
        self.assertEqual(self.meter.entered, [False, True])

    def test_exception_resets_native_route_and_retains_job(self):
        self.voice.synthesize("warm")
        with self.assertRaises(RuntimeError):
            self.voice.render(work(True, "fail"))
        self.assertIsNone(self.meter.current)
        self.assertFalse(self.trace["jobs"][0]["finished"])
        self.assertEqual(self.trace["jobs"][0]["scope"], [1, 48, 48])


def proof():
    return dict(study="D56", mode="pace", plan="a" * 64, previous="b" * 64, status="pass",
                return_code=0, initial=dict(ram=9394, diskpages=6394, out=9), swap_initial=[1, 810, 1],
                after=dict(ram=3750, diskpages=2580, out=9), swap_after=[1, 810, 1], samples=3,
                concurrent=1, elapsed=92, combined=6144 * 2**20, limit=6144, deadline=246, empty_group=True,
                physical=1024, rss=1024, pid=123, grant_ns=14, receipt="c" * 64)


def grant(record):
    data = copy.deepcopy(record)
    data.update(status="admitted", after=data["initial"], swap_after=data["swap_initial"])
    return data


class GuardTest(unittest.TestCase):
    def test_exact_start_and_active_floors(self):
        record = proof()
        self.assertTrue(admitted(record, True, 6144, record["initial"], record["swap_initial"]))
        self.assertTrue(admitted(record, False, 6144, record["after"], record["swap_after"]))

    def test_no_drift_or_competing_pressure(self):
        for change in (dict(ram=9393), dict(diskpages=6393), dict(out=10)):
            record = proof()
            self.assertFalse(admitted(record, True, 6144, record["initial"] | change, record["swap_initial"]))
        for sample in ([1, 809, 1], [2, 810, 1], [1, 810, 2]):
            record = proof()
            self.assertFalse(admitted(record, False, 6144, record["after"], sample))

    def test_admission_and_guard_must_describe_same_launch(self):
        record = proof()
        launch = grant(record)
        validate(launch, record, "pace", "a" * 64, "b" * 64)
        for key, value in (("pid", 124), ("grant_ns", 15), ("initial", record["after"]),
                           ("mode", "build"), ("plan", "b" * 64), ("previous", None), ("limit", 6145)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate(launch | {key: value}, record, "pace", "a" * 64, "b" * 64)

    def test_any_resource_or_receipt_failure_blocks(self):
        record = proof()
        for key, value in (("status", "hold"), ("combined", 6144 * 2**20 + 1),
                           ("return_code", 1), ("empty_group", False), ("samples", 0),
                           ("swap_after", [1, 900, 2]), ("elapsed", 246.1), ("elapsed", float("nan")),
                           ("after", dict(ram=3749, diskpages=2580, out=9))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate(grant(record), record | {key: value}, "pace", "a" * 64, "b" * 64)

    def test_source_seal_and_single_exposed_input(self):
        self.assertEqual(len(contract.registration()), 64)
        spec = contract.protocol()
        self.assertEqual(spec["input"]["exposed_unique_recordings"], 1)
        self.assertEqual(spec["order"], list(contract.ORDER))
        self.assertEqual(spec["pairs"], list(map(list, contract.PAIRS)))
        self.assertFalse(spec["lookahead_implemented"])
        self.assertEqual(spec["attempts"]["retry"], 0)
