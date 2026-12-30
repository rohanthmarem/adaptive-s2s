import os
import platform
import shutil
import subprocess
from pathlib import Path
from time import perf_counter_ns

from scripts.decode_d51 import LIB, MOONSHINE, SOURCE as D51_SOURCE, WHEEL, digest, read, require, sha
from scripts.decode_d51.build import IMPLEMENTATION, ORIGINAL, api_pins, blob, checked
from scripts.decode_d51.instrument import instrument

from . import API, OUTPUT, SOURCE, result

BUILD = OUTPUT / "build"
SRC = BUILD / "src"
TARGET = BUILD / "obj"
MODEL = "moonshine-streaming-model.cpp"
FRONTEND = """  if (split_frontend) {
    RETURN_ON_ERROR(ort_session_from_path(
        ort_api, ort_env, ort_session_options, frontend_model_path.c_str(),
        &frontend_session, &frontend_mmapped_data,
        &frontend_mmapped_data_size));
    RETURN_ON_NULL(frontend_session);
    RETURN_ON_ERROR(
        load_frontend_split_weights_from_path(frontend_weights_path.c_str()));
  } else {
    RETURN_ON_ERROR(ort_session_from_path(
        ort_api, ort_env, ort_session_options, frontend_path.c_str(),
        &frontend_session, &frontend_mmapped_data,
        &frontend_mmapped_data_size));
    RETURN_ON_NULL(frontend_session);
  }"""
SCOPED = """  if (!split_frontend) return 1;
  RETURN_ON_ERROR(d52::session(
      ort_api, ort_session_options, std::getenv("D52_FRONTEND"),
      [&](OrtSessionOptions *options) {
        return ort_session_from_path(
            ort_api, ort_env, options, frontend_model_path.c_str(),
            &frontend_session, &frontend_mmapped_data,
            &frontend_mmapped_data_size);
      }));
  RETURN_ON_NULL(frontend_session);
  RETURN_ON_ERROR(
      load_frontend_split_weights_from_path(frontend_weights_path.c_str()));"""


def replace_frontend(text):
    header = '#include "ort-utils.h"\n'
    require(text.count(header) == text.count(FRONTEND) == 1, "split frontend source drift")
    return text.replace(header, header + '#include "frontend.hpp"\n').replace(FRONTEND, SCOPED)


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
    shutil.copyfile(D51_SOURCE / "stage.hpp", SRC / "d51.hpp")
    model = SRC / MODEL
    before = digest(model)
    require(before == plan["native"]["original_cpp_sha256"] and not (SRC / "frontend.hpp").exists(), "frontend source")
    model.write_text(replace_frontend(model.read_text()))
    shutil.copyfile(SOURCE / "frontend.hpp", SRC / "frontend.hpp")
    return {"tree": sha(tree.encode()), "entries": count, "original": sha(original), "instrumented": digest(path),
            "model": before, "scoped": digest(model), "frontend": digest(SRC / "frontend.hpp")}


def check_binary(plan, library):
    api_pins(API, library)
    path = API / LIB
    dependencies = checked("otool", "-L", path).splitlines()[1:]
    require(any("@rpath/" + plan["native"]["ort"] in dep for dep in dependencies)
            and "path @loader_path " in checked("otool", "-l", path), "unexpected ORT linkage")
    names = set(checked("nm", "-gjU", path).splitlines())
    require({"_d52_take", "_d51_arm", "_d51_read", "_moonshine_transcribe_stream"} <= names, "missing telemetry")
    checked("codesign", "--verify", path)
    return dependencies


def commands():
    calls = []
    for source, target in ((D51_SOURCE, "stage_test"), (SOURCE, "options_test")):
        path = str(BUILD / target)
        calls.extend([["clang++", "-std=c++17", "-O1", "-UNDEBUG", str(source / "fixtures.cpp"), "-o", path], [path]])
    return calls + [
        ["cmake", "-S", str(SRC), "-B", str(TARGET), "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
         "-DCMAKE_OSX_ARCHITECTURES=arm64", "-DCMAKE_OSX_DEPLOYMENT_TARGET=15.0", "-DFETCHCONTENT_FULLY_DISCONNECTED=ON"],
        ["cmake", "--build", str(TARGET), "--target", "moonshine", "--parallel", "1"],
    ]


def build(plan):
    require(platform.system() == "Darwin" and platform.machine() == "arm64", "expected macOS arm64")
    begin = perf_counter_ns()
    pins = api_pins(WHEEL)
    snapshot = checkout(plan)
    schedule = commands()
    elapsed = []
    with (BUILD / "compile.log").open("xb") as log:
        for command in schedule:
            start = perf_counter_ns()
            subprocess.run(command, check=True, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            elapsed.append(perf_counter_ns() - start)
    for name in pins:
        destination = API / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(TARGET / "libmoonshine.dylib" if name == LIB else WHEEL / name, destination)
    library = digest(API / LIB)
    return {
        "snapshot": snapshot, "library": library, "stock": pins[LIB], "commands": schedule, "elapsed_ns": elapsed,
        "compiler": checked("clang++", "--version").splitlines()[0],
        "dependencies": check_binary(plan, library), "fixtures": fixture_pins(),
        "log": digest(BUILD / "compile.log"), "setup_ns": perf_counter_ns() - begin,
    }


def fixture_pins():
    return {key: digest(BUILD / key) for key in ("stage_test", "options_test")}


def verify_build(plan):
    data = result("build")
    require(data["commands"] == commands() and len(data["elapsed_ns"]) == len(commands())
            and all(type(t) is int and t > 0 for t in data["elapsed_ns"])
            and data["stock"] == api_pins(WHEEL)[LIB] and data["log"] == digest(BUILD / "compile.log")
            and data["fixtures"] == fixture_pins(), "build artifacts")
    require(data["library"] == digest(TARGET / "libmoonshine.dylib")
            and data["dependencies"] == check_binary(plan, data["library"]), "binary")
    original = (ORIGINAL / "upstream/core/transcriber.cpp").read_bytes()
    require(sha(original) == data["snapshot"]["original"] and
            digest(SRC / "transcriber.cpp") == data["snapshot"]["instrumented"] == sha(instrument(original.decode()).encode())
            and digest(SRC / "d51.hpp") == digest(D51_SOURCE / "stage.hpp"), "native source")
    snapshot = data["snapshot"]
    model = (ORIGINAL / "upstream/core" / MODEL).read_bytes()
    require(sha(model) == snapshot["model"] == plan["native"]["original_cpp_sha256"]
            and digest(SRC / MODEL) == snapshot["scoped"] == sha(replace_frontend(model.decode()).encode())
            and digest(SRC / "frontend.hpp") == snapshot["frontend"] == digest(SOURCE / "frontend.hpp"),
            "frontend source")
    return {"library": data["library"], "stock": data["stock"], "snapshot": snapshot}
