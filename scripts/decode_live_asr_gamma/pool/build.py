from __future__ import annotations

import ctypes
import os
import platform
import resource
import shutil
import subprocess
import unittest
from time import monotonic
from unittest.mock import patch

from ..efficient import native
from ..prefix import build as offline
from . import instrument, telemetry
from .plan import API, CODE, OUT, SETTING, SPEC, source


def compile_library():
    if platform.system() + "-" + platform.machine() != native.SOURCE["platform"]:
        raise ValueError("Expected Apple Silicon")
    hashes = native.pinned_api()
    native.verify_api(native.WHEEL, hashes)
    started = monotonic()
    with patch.multiple(offline, OUT=OUT, SPEC=SPEC, instrument=instrument):
        count = offline.checkout()
    folder = OUT / "build"
    configure = [
        "cmake", "-S", str(OUT / "src"), "-B", str(folder), "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_OSX_ARCHITECTURES=arm64",
        "-DCMAKE_OSX_DEPLOYMENT_TARGET=15.0", "-DFETCHCONTENT_FULLY_DISCONNECTED=ON",
    ]
    compile_target = ["cmake", "--build", str(folder), "--target", "moonshine", "--parallel", "1"]
    with (OUT / "compile.log").open("x") as log:
        for command in (configure, compile_target):
            subprocess.run(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, check=True)
    for name in hashes:
        target = API / name
        target.parent.mkdir(parents=True, exist_ok=True)
        orig = folder / "libmoonshine.dylib" if name == native.LIB else native.WHEEL / name
        shutil.copyfile(orig, target)
    library = API / native.LIB
    deps = native.command("otool", "-L", library)
    if (
        "@rpath/" + native.SOURCE["ort"] not in deps
        or "path @loader_path " not in native.command("otool", "-l", library)
        or source.digest(library) == hashes[native.LIB]
    ):
        raise ValueError("Unverified native binary")
    native.command("codesign", "--verify", library)
    native.verify_api(API, hashes | {native.LIB: source.digest(library)})
    native.verify_api(native.WHEEL, hashes)
    return {
        "source": native.SOURCE, "offline_blobs": count, "stock": hashes[native.LIB],
        "library": source.digest(library), "ort": hashes[native.ORT], "configure": configure,
        "build": compile_target, "dependencies": deps.splitlines()[1:], "build_s": monotonic() - started,
        "modified": {name: source.digest(OUT / "src" / name) for name in (
            "moonshine-streaming-model.cpp", "meter.hpp", "session.hpp",
        )},
        "compiler": native.command("clang++", "--version").splitlines()[0],
        "cmake": native.command("cmake", "--version").splitlines()[0],
    }


def native_tests():
    checks = []
    for name, modes in (("meter", [()]), ("session", [("invalid",), ("native",), ("shared",)])):
        test = OUT / ("test_" + name)
        command = [
            "clang++", "-std=c++20", "-Wall", "-Wextra", "-pedantic", "-Werror", "-O2",
            str(CODE / ("test_" + name + ".cpp")), "-o", str(test),
        ]
        subprocess.run(command, stdin=subprocess.DEVNULL, check=True)
        for args in modes:
            subprocess.run([test, *args], stdin=subprocess.DEVNULL, check=True)
        checks.append({"command": command, "runs": [list(args) for args in modes], "sha256": source.digest(test)})
    return checks


def run():
    from . import test_pool

    for path in CODE.glob("*.py"):
        compile(path.read_bytes(), str(path), "exec", dont_inherit=True)
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_pool)
    result = unittest.TextTestRunner().run(suite)
    if not result.wasSuccessful() or result.testsRun != test_pool.COUNT or result.skipped:
        raise ValueError("Incomplete synthetic tests")
    checks = native_tests()
    print("verified", result.testsRun, "synthetic cases and native assertions", flush=True)
    receipt = compile_library()
    if SETTING in os.environ:
        raise ValueError("Unexpected inherited pool setting")
    lib = ctypes.CDLL(str((API / native.LIB).resolve(strict=True)))
    row = telemetry.Totals()
    lib.adaptive_pool_finish.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
    if (
        lib.adaptive_pool_mode() != 0 or lib.adaptive_pool_start()
        or lib.adaptive_pool_finish(ctypes.byref(row), ctypes.sizeof(row))
        or row.export() or getattr(lib, "adaptive_prefix_mode", None)
    ):
        raise ValueError("Invalid instrumentation before model creation")
    return {
        "build": receipt, "tests": result.testsRun, "native_unit": checks,
        "abi": ctypes.sizeof(row), "inference": False,
        "peak": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "child_peak": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
    }
