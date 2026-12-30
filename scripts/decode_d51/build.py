from __future__ import annotations

import hashlib
import os
import platform
import shutil
import subprocess
from pathlib import Path
from time import perf_counter_ns

from . import API, LIB, MOONSHINE, OUTPUT, SOURCE, WHEEL, digest, read, require, result, sha
from .instrument import instrument

ORIGINAL = Path("out/decode/live_asr/gamma/efficient")
IMPLEMENTATION = Path("experiments/decode/live_asr/gamma/efficient/replication/implementation.json")
BUILD = OUTPUT / "build"
SRC = BUILD / "src"
TARGET = BUILD / "obj"


def checked(*args, cwd=None, timeout=10):
    return subprocess.check_output(args, cwd=cwd, text=True, stdin=subprocess.DEVNULL, timeout=timeout).strip()


def api_pins(folder, replacement=None):
    pins = read(MOONSHINE)["api"]
    if replacement:
        require(pins[LIB] != replacement, "missing rebuilt library")
        pins[LIB] = replacement
    for name, value in pins.items():
        path = folder / name
        require(path.resolve().is_relative_to(folder.resolve()) and digest(path) == value, "API " + name)
    return pins


def blob(path, link=None):
    n = path.stat().st_size if link is None else len(link)
    value = hashlib.sha1(f"blob {n}\0".encode(), usedforsecurity=False)
    if link is None:
        with path.open("rb") as src:
            while part := src.read(131072):
                value.update(part)
    else:
        value.update(link)
    return value.hexdigest()


def checkout(plan):
    os.environ.update(GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="file", GIT_TERMINAL_PROMPT="0")
    upstream = ORIGINAL / "upstream"
    baseline = read(IMPLEMENTATION)["build"]
    rev = plan["native"]["revision"]
    require(rev == baseline["source"]["commit"] == checked("git", "rev-parse", "HEAD", cwd=upstream), "revision")
    tree = checked("git", "ls-tree", "-rz", rev, "core", cwd=upstream)
    SRC.mkdir()
    count = 0
    lfs = dict(baseline["patch"]["lfs"])
    for row in tree.rstrip("\0").split("\0"):
        header, name = row.split("\t", 1)
        mode, kind, oid = header.split()
        relative = Path(name).relative_to("core")
        require(".." not in relative.parts and kind == "blob", "unexpected tree entry")
        if relative.is_relative_to("third-party/onnxruntime/lib"):
            continue
        origin = upstream / name
        require(origin.resolve().is_relative_to((upstream / "core").resolve()), "external source")
        target = SRC / relative
        target.parent.mkdir(exist_ok=True, parents=True)
        if mode == "120000":
            link = os.readlink(origin)
            require(not os.path.isabs(link) and blob(origin, os.fsencode(link)) == oid, "symlink")
            target.symlink_to(link)
        else:
            require(not origin.is_symlink() and blob(origin) == oid, "modified source " + name)
            if str(relative) in lfs:
                entry = lfs.pop(str(relative))
                origin = ORIGINAL / "src" / relative
                require(entry["bytes"] == origin.stat().st_size and entry["sha256"] == digest(origin), "LFS")
            shutil.copy(origin, target)
        count += 1
    require(not lfs and digest(SRC / "moonshine-streaming-model.cpp") == baseline["patch"]["upstream_sha256"],
            "source tree")
    ort = plan["native"]["ort"]
    dest = SRC / "third-party/onnxruntime/lib/macos/arm64" / ort
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(WHEEL / "moonshine_voice" / ort, dest)
    require(digest(dest) == read(MOONSHINE)["api"]["moonshine_voice/" + ort], "ORT")
    path = SRC / "transcriber.cpp"
    original = path.read_bytes()
    path.write_text(instrument(original.decode()))
    shutil.copyfile(SOURCE / "stage.hpp", SRC / "d51.hpp")
    return {"tree": sha(tree.encode()), "entries": count, "original": sha(original), "instrumented": digest(path)}


def check_binary(plan, library):
    api_pins(API, library)
    path = API / LIB
    dependencies = checked("otool", "-L", path).splitlines()[1:]
    require(any("@rpath/" + plan["native"]["ort"] in dep for dep in dependencies)
            and "path @loader_path " in checked("otool", "-l", path), "unexpected ORT linkage")
    names = set(checked("nm", "-gjU", path).splitlines())
    require({"_d51_arm", "_d51_read", "_moonshine_transcribe_stream"} <= names, "missing telemetry")
    checked("codesign", "--verify", path)
    return dependencies


def build(plan):
    require(platform.system() == "Darwin" and platform.machine() == "arm64", "expected macOS arm64")
    begin = perf_counter_ns()
    pins = api_pins(WHEEL)
    snapshot = checkout(plan)
    fixture = BUILD / "native_test"
    commands = [
        ["clang++", "-std=c++17", "-O1", "-UNDEBUG", str(SOURCE / "fixtures.cpp"), "-o", str(fixture)],
        [str(fixture)],
        ["cmake", "-S", str(SRC), "-B", str(TARGET), "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
         "-DCMAKE_OSX_ARCHITECTURES=arm64", "-DCMAKE_OSX_DEPLOYMENT_TARGET=15.0", "-DFETCHCONTENT_FULLY_DISCONNECTED=ON"],
        ["cmake", "--build", str(TARGET), "--target", "moonshine", "--parallel", "1"],
    ]
    elapsed = []
    with (BUILD / "compile.log").open("xb") as log:
        for command in commands:
            start = perf_counter_ns()
            subprocess.run(command, check=True, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            elapsed.append(perf_counter_ns() - start)
    for name in pins:
        destination = API / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(TARGET / "libmoonshine.dylib" if name == LIB else WHEEL / name, destination)
    library = digest(API / LIB)
    return {
        "snapshot": snapshot, "library": library, "stock": pins[LIB], "commands": commands, "elapsed_ns": elapsed,
        "compiler": checked("clang++", "--version").splitlines()[0],
        "dependencies": check_binary(plan, library), "fixture": digest(fixture),
        "log": digest(BUILD / "compile.log"), "setup_ns": perf_counter_ns() - begin,
    }


def verify_build(plan):
    data = result("build")
    require(data["stock"] == api_pins(WHEEL)[LIB] and data["log"] == digest(BUILD / "compile.log")
            and data["fixture"] == digest(BUILD / "native_test"), "build artifacts")
    require(data["library"] == digest(TARGET / "libmoonshine.dylib")
            and data["dependencies"] == check_binary(plan, data["library"]), "binary")
    original = (ORIGINAL / "upstream/core/transcriber.cpp").read_bytes()
    require(sha(original) == data["snapshot"]["original"] and
            digest(SRC / "transcriber.cpp") == data["snapshot"]["instrumented"] == sha(instrument(original.decode()).encode())
            and digest(SRC / "d51.hpp") == digest(SOURCE / "stage.hpp"), "native source")
    return {"library": data["library"], "stock": data["stock"], "snapshot": data["snapshot"]}
