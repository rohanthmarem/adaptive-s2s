from __future__ import annotations

import ctypes
import resource
import subprocess
import unittest
from unittest.mock import patch

from ..efficient import native
from ..pool import build as compiler
from . import instrument, telemetry
from .plan import API, CODE, OUT, SPEC, source


def run():
    from . import test_width

    for path in sorted(CODE.glob("*.py")):
        compile(path.read_bytes(), str(path), "exec", dont_inherit=True)
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_width)
    result = unittest.TextTestRunner().run(suite)
    if not result.wasSuccessful() or result.testsRun != test_width.COUNT or result.skipped:
        raise ValueError("Incomplete synthetic checks")
    test = OUT / "test_native"
    command = [
        "clang++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-pedantic", "-O2",
        str(CODE / "test_native.cpp"), "-o", str(test),
    ]
    subprocess.run(command, stdin=subprocess.DEVNULL, check=True)
    arms = ["invalid", "zero", "eight"]
    for arm in arms:
        subprocess.run([test, arm], stdin=subprocess.DEVNULL, check=True)
    print("verified", result.testsRun, "synthetic cases and native assertions", flush=True)
    with patch.multiple(compiler, OUT=OUT, API=API, SPEC=SPEC, instrument=instrument):
        receipt = compiler.compile_library()
    lib = ctypes.CDLL(str((API / native.LIB).resolve(strict=True)))
    snap = telemetry.snapshot(lib)
    lib.adaptive_width_finish.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
    events = (telemetry.Event * 2048)()
    if (
        snap["mode"] != -1 or any(any(row.values()) for row in snap["pools"].values())
        or snap["clock"] != sorted(snap["clock"]) or lib.adaptive_width_start()
        or lib.adaptive_width_finish(events, ctypes.sizeof(events))
    ):
        raise ValueError("Unexpected observation before model creation")
    return {
        "build": receipt, "tests": result.testsRun, "native_unit": command, "arms": arms,
        "unit_sha256": source.digest(test), "event_bytes": ctypes.sizeof(telemetry.Event),
        "abi": snap, "inference": False, "peak": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "child_peak": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
    }
