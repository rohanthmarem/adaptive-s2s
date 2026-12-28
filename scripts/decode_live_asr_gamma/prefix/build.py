from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import resource
import shutil
import subprocess
import unittest
from pathlib import Path
from time import monotonic
from unittest.mock import patch

from ..cadence_secondary import git_blob
from ..efficient import native
from . import instrument, telemetry
from .plan import API, CODE, OUT, SPEC, source


def checkout():
    os.environ.update(GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="file", GIT_TERMINAL_PROMPT="0")
    pinned = SPEC["sources"]
    upstream = native.OUT / "upstream"
    record = source.read(Path(pinned["inputs"]))["build"]
    sha = pinned["source_commit"]
    if (
        native.SOURCE != record["source"] or native.SOURCE["commit"] != sha
        or native.command("git", "rev-parse", "HEAD", cwd=upstream) != sha
    ):
        raise ValueError("Different Moonshine source")
    tree = native.command("git", "ls-tree", "-rz", sha, "core", cwd=upstream)
    folder = OUT / "src"
    folder.mkdir()
    count = 0
    for row in tree.rstrip("\0").split("\0"):
        header, key = row.split("\t", 1)
        mode, kind, oid = header.split()
        name = key.removeprefix("core/")
        if name.startswith("third-party/onnxruntime/lib/"):
            continue
        src = upstream / key
        dst = folder / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if kind != "blob" or not src.resolve().is_relative_to((upstream / "core").resolve()):
            raise ValueError("Unexpected source object " + name)
        if mode == "120000":
            link = os.readlink(src)
            raw = os.fsencode(link)
            digest = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw, usedforsecurity=False)
            if os.path.isabs(link) or digest.hexdigest() != oid:
                raise ValueError("Unexpected symlink")
            dst.symlink_to(link)
            continue
        if git_blob(src) != oid:
            raise ValueError("Unexpected source bytes " + name)
        if name in record["patch"]["lfs"]:
            expected = record["patch"]["lfs"][name]
            src = native.OUT / "src" / name
            if src.stat().st_size != expected["bytes"] or source.digest(src) != expected["sha256"]:
                raise ValueError("Changed offline LFS object")
        shutil.copy(src, dst)
        count += 1
    ort = folder / "third-party/onnxruntime/lib/macos/arm64" / native.SOURCE["ort"]
    ort.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(native.WHEEL / native.ORT, ort)
    if (
        source.digest(ort) != pinned["ort_sha256"]
        or source.digest(folder / "moonshine-streaming-model.cpp") != pinned["upstream_sha256"]
    ):
        raise ValueError("Unpinned runtime or decoder")
    instrument.install(folder)
    return count


def build():
    if platform.system() + "-" + platform.machine() != native.SOURCE["platform"]:
        raise ValueError("Expected Apple Silicon")
    hashes = native.pinned_api()
    native.verify_api(native.WHEEL, hashes)
    started = monotonic()
    count = checkout()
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
    return {
        "source": native.SOURCE, "offline_blobs": count, "stock": hashes[native.LIB],
        "library": source.digest(library), "ort": hashes[native.ORT], "configure": configure,
        "build": compile_target, "dependencies": deps.splitlines()[1:], "build_s": monotonic() - started,
        "modified": {name: source.digest(OUT / "src" / name) for name in (
            "moonshine-streaming-model.cpp", "transcriber.cpp", "prefix.hpp", "native.hpp",
        )},
        "compiler": native.command("clang++", "--version").splitlines()[0],
        "cmake": native.command("cmake", "--version").splitlines()[0],
    }


def run():
    from . import test_probe

    for path in CODE.glob("*.py"):
        compile(path.read_bytes(), str(path), "exec", dont_inherit=True)
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_probe)
    result = unittest.TextTestRunner().run(suite)
    if not result.wasSuccessful() or result.testsRun != 16 or result.skipped:
        raise ValueError("Incomplete synthetic checks")
    test = OUT / "unit"
    command = [
        "clang++", "-std=c++20", "-Wall", "-Wextra", "-pedantic", "-Werror", "-O2",
        str(CODE / "test_prefix.cpp"), str(CODE / "test_session.cpp"), "-o", str(test),
    ]
    subprocess.run(command, stdin=subprocess.DEVNULL, check=True)
    subprocess.run([test], stdin=subprocess.DEVNULL, check=True)
    print("verified", result.testsRun, "synthetic cases and native assertions", flush=True)
    receipt = build()
    with patch.dict(os.environ, {"ADAPTIVE_PREFIX_PROBE": "shadow"}):
        lib = ctypes.CDLL(str((API / native.LIB).resolve(strict=True)))
        probe = telemetry.Probe(lib, "shadow")
        probe.start()
        if probe.finish():
            raise ValueError("Nonempty native instrumentation at startup")
    return {
        "build": receipt, "tests": result.testsRun, "native_unit": command, "unit_sha256": source.digest(test),
        "abi": ctypes.sizeof(telemetry.Row), "inference": False,
        "peak": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "child_peak": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
    }
