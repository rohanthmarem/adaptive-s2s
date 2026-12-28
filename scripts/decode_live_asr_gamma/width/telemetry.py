from __future__ import annotations

import ctypes
from time import perf_counter_ns, process_time_ns

from ..prefix import telemetry as prior
from .plan import GRAPHS, MODES, SPEC, TARGETS

INTEGER = ctypes.c_uint64
FIELDS = ("configured", "created", "started", "live", "exited", "joined")


def counts(lib):
    array = (INTEGER * (len(FIELDS) * len(TARGETS)))()
    fn = lib.adaptive_width_counts
    fn.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
    if fn(ctypes.byref(array), ctypes.sizeof(array)):
        raise ValueError("Counter layout")
    return {
        name: dict(zip(FIELDS, array[i * len(FIELDS):(i + 1) * len(FIELDS)], strict=True))
        for i, name in enumerate(TARGETS)
    }


def snapshot(lib):
    if any(getattr(lib, k, None) is not None for k in ("adaptive_prefix_mode", "adaptive_pool_mode")):
        raise ValueError("Unexpected library hook")
    if getattr(lib, "adaptive_width_mode", None) is None:
        return {"mode": None, "pools": None, "clock": None}
    fn = lib.adaptive_width_time
    fn.restype = INTEGER
    before = perf_counter_ns()
    native = fn()
    after = perf_counter_ns()
    return {"mode": lib.adaptive_width_mode(), "pools": counts(lib), "clock": [before, native, after]}


def validate_snapshot(arm, data):
    if arm == "wheel":
        if data != {"mode": None, "pools": None, "clock": None}:
            raise ValueError("Instrumented wheel")
        return
    n = SPEC["runtime"]["live_ort_workers_per_target"][arm]
    expected = dict(zip(FIELDS, [1, n, n, n, 0, 0], strict=True))
    if (
        data["mode"] != MODES[arm] or data["pools"] != dict.fromkeys(TARGETS, expected)
        or sorted(data["clock"]) != data["clock"]
    ):
        raise ValueError("Incorrect direct worker counts or clock")


class Event(ctypes.Structure):
    _fields_ = [(k, INTEGER) for k in ("stage", "begin", "end", "cpu_begin", "cpu_end", "error")]


class Probe:
    def __init__(self, lib, arm):
        if lib.adaptive_width_mode() != MODES[arm]:
            raise ValueError("Wrong native width")
        self.lib = lib
        lib.adaptive_width_finish.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
        self.events = (Event * 2048)()

    def start(self):
        if self.lib.adaptive_width_start():
            raise ValueError("Nested measurement")

    def finish(self):
        n = self.lib.adaptive_width_finish(self.events, ctypes.sizeof(self.events))
        if not 0 <= n <= len(self.events):
            raise ValueError("Native timeline overflow")
        return [
            [e.stage, e.begin, e.end, e.cpu_begin, e.cpu_end, e.error]
            for e in self.events[:n]
        ]


def records(base, arm):
    class Record(prior.measured_record(base, arm if arm in MODES else None)):
        def create_stream(self, *, update_interval):
            stream = super().create_stream(update_interval=update_interval)
            invoke = self.native.update_transcription

            def measured(*args, **kwargs):
                cpu = process_time_ns()
                start = perf_counter_ns()
                result = invoke(*args, **kwargs)
                self.updates[-1]["ns"] = [start, perf_counter_ns(), cpu, process_time_ns()]
                return result

            self.native.update_transcription = measured
            return stream

        def receipt(self, audio, trace):
            capture = super().receipt(audio, trace)
            return capture | {
                "operations": getattr(self.handle, "_observed_operations", []),
                "submissions": getattr(self.handle, "_observed_submissions", []),
            }

    return Record


def timed(original):
    def invoke(turn, name, method, *args):
        cpu = process_time_ns()
        start = perf_counter_ns()
        try:
            return original(turn, name, method, *args)
        finally:
            stop, used = perf_counter_ns(), process_time_ns()
            if not hasattr(turn, "_observed_operations"):
                turn._observed_operations = []
            turn._observed_operations.append([name, start, stop, cpu, used, len(args[0]) if name == "push" else 0])
    return invoke


def submitted(original):
    def invoke(turn, first_sample, audio16):
        start = perf_counter_ns()
        accepted = original(turn, first_sample, audio16)
        stop = perf_counter_ns()
        if not hasattr(turn, "_observed_submissions"):
            turn._observed_submissions = []
        turn._observed_submissions.append([first_sample, len(audio16), start, stop, accepted])
        return accepted
    return invoke


def validate_update(update, arm):
    begin, end, cpu_start, cpu_end = update["ns"]
    if end < begin or cpu_end < cpu_start or (arm == "wheel" and update["events"]):
        raise ValueError("Invalid update clocks")
    wall, cpu = begin, 0
    for stage, start, stop, a, b, error in update["events"]:
        if not (0 <= stage < len(GRAPHS) and wall <= start < stop <= end and cpu <= a <= b and not error):
            raise ValueError("Native clock order or inference failure")
        wall, cpu = stop, b
