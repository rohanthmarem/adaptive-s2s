from __future__ import annotations

import ctypes

from .plan import SPEC

GRAPHS = tuple(SPEC["runtime"]["graphs"])
MODES = {"native": 1, "shared": 2}


def verify_start(arm, threads):
    if threads != SPEC["runtime"]["expected_startup_threads"][arm]:
        raise ValueError("Unexpected startup thread count")


class Stage(ctypes.Structure):
    _fields_ = [
        (key, ctypes.c_uint64)
        for key in ("calls", "failures", "wall", "cpu", "peak_wall")
    ]

    def export(self):
        if (
            self.failures or self.peak_wall > self.wall or bool(self.wall) != bool(self.calls)
            or (not self.calls and self.cpu) or (self.calls == 1 and self.peak_wall != self.wall)
        ):
            raise ValueError("Invalid stage telemetry")
        return {key: getattr(self, key) for key, _ in self._fields_}


class Totals(ctypes.Structure):
    _fields_ = [("values", Stage * len(GRAPHS))]

    def export(self):
        values = dict(zip(GRAPHS, (stage.export() for stage in self.values), strict=True))
        return [values] if any(v["calls"] for v in values.values()) else []


class Probe:
    def __init__(self, lib, arm):
        lib.adaptive_pool_finish.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
        if lib.adaptive_pool_mode() != MODES[arm]:
            raise ValueError("Unexpected native pool marker")
        self.lib = lib
        self.row = Totals()

    def start(self):
        if self.lib.adaptive_pool_start():
            raise RuntimeError("Nested native update")

    def finish(self):
        if self.lib.adaptive_pool_finish(ctypes.byref(self.row), ctypes.sizeof(self.row)):
            raise RuntimeError("Unpaired native update or incompatible ABI")
        return self.row.export()
