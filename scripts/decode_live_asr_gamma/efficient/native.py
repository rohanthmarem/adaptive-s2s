from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from time import monotonic

CODE = Path(__file__).resolve().parent
ROOT = Path("experiments/decode/live_asr/gamma/efficient")
OUT = Path("out/decode/live_asr/gamma/efficient")
WHEEL = Path("out/decode/live_asr_pinned_55b601ea/api")
STAGE = OUT / "api"
BUILD = OUT / "build.json"
SPEC = json.loads((ROOT / "protocol.json").read_bytes())
SOURCE = SPEC["source"]
LIB = "moonshine_voice/libmoonshine.dylib"
ORT = "moonshine_voice/" + SOURCE["ort"]
SETTING = "ADAPTIVE_ASR_SESSION"
ANCHOR = "  ort_configure_ort_file_session(ort_api, ort_session_options);"
CALL = "  adaptive_session.store(configure_streaming_ort(ort_api, ort_session_options));"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def instrument(source):
    if source.count(ANCHOR) != 1 or CALL in source:
        raise ValueError("Unexpected Moonshine streaming constructor")
    return '#include "session.hpp"\n' + source.replace(ANCHOR, ANCHOR + "\n" + CALL)


def pinned_api():
    path = ROOT.parent.parent / "assets.json"
    if digest(path) != SPEC["references"]["../assets.json"]:
        raise ValueError("Changed Moonshine manifest")
    return json.loads(path.read_bytes())["api"]


def verify_api(root, hashes):
    if any(digest(root / name) != expected for name, expected in hashes.items()):
        raise ValueError("Unexpected Moonshine runtime contents")


def command(*args, cwd=None, timeout=10):
    return subprocess.run(
        list(map(str, args)),
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
        text=True,
        check=True,
    ).stdout.strip()


def resolve_sources(core):
    entries = {}
    for name in (
        "cpp-annote/src/community1_cpp_annote_embedded.cpp",
        "moonshine-tts/src/zipvoice-voices-data.cpp",
    ):
        source = core / name
        header, oid, size = source.read_text().splitlines()
        if header != "version https://git-lfs.github.com/spec/v1" or not oid.startswith("oid sha256:"):
            raise ValueError("Expected a pinned Git LFS pointer")
        expected = oid.removeprefix("oid sha256:")
        length = int(size.removeprefix("size "))
        url = f"https://media.githubusercontent.com/media/moonshine-ai/moonshine/{SOURCE['commit']}/core/{name}"
        target = source.with_suffix(".download")
        command(
            "curl", "--fail", "--silent", "--show-error", "--location", "--connect-timeout", "6",
            "--max-time", "40", "--max-filesize", str(length), "--output", target, url, timeout=45,
        )
        if target.stat().st_size != length or digest(target) != expected:
            raise ValueError("Upstream object failed Git LFS size or digest check")
        target.replace(source)
        entries[name] = {"sha256": expected, "bytes": length}
    return entries


def checkout():
    repo = OUT / "upstream"
    os.environ.update(GIT_TERMINAL_PROMPT="0", GIT_LFS_SKIP_SMUDGE="1")
    command(
        "git", "clone", "--depth=1", "--single-branch", "--no-checkout", "--filter=blob:none",
        "--branch", SOURCE["tag"], SOURCE["repository"], repo, timeout=45,
    )
    if command("git", "rev-parse", "HEAD", cwd=repo) != SOURCE["commit"]:
        raise ValueError("Unexpected Moonshine tag")
    command(
        "git", "sparse-checkout", "set", "--no-cone", "/core/", "!/core/third-party/onnxruntime/lib/",
        cwd=repo, timeout=60,
    )
    command("git", "checkout", "--detach", SOURCE["commit"], cwd=repo, timeout=75)
    core = OUT / "src"
    shutil.copytree(repo / "core", core)
    objects = resolve_sources(core)
    lib = core / "third-party/onnxruntime/lib/macos/arm64" / SOURCE["ort"]
    lib.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(WHEEL / ORT, lib)
    unit = core / "moonshine-streaming-model.cpp"
    original = digest(unit)
    shutil.copyfile(CODE / "session.hpp", core / "session.hpp")
    unit.write_text(instrument(unit.read_text()))
    return {"upstream_sha256": original, "instrumented_sha256": digest(unit), "lfs": objects}


def build():
    if platform.system() + "-" + platform.machine() != SOURCE["platform"]:
        raise RuntimeError("Expected Apple Silicon")
    hashes = pinned_api()
    verify_api(WHEEL, hashes)
    start = monotonic()
    patch = checkout()
    fetched = monotonic()
    build_dir = OUT / "build"
    configure = [
        "cmake", "-S", str(OUT / "src"), "-B", str(build_dir), "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=" + SOURCE["mode"], "-DCMAKE_OSX_ARCHITECTURES=arm64",
        "-DCMAKE_OSX_DEPLOYMENT_TARGET=15.0", "-DFETCHCONTENT_FULLY_DISCONNECTED=ON",
    ]
    compile_target = [
        "cmake", "--build", str(build_dir), "--target", SOURCE["target"], "--parallel", str(SOURCE["jobs"]),
    ]
    with (OUT / "compile.log").open("x") as log:
        for args in (configure, compile_target):
            subprocess.run(args, check=True, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    built = monotonic()
    for name in hashes:
        destination = STAGE / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        origin = build_dir / "libmoonshine.dylib" if name == LIB else WHEEL / name
        shutil.copyfile(origin, destination)
    deps = command("otool", "-L", STAGE / LIB)
    if "@rpath/" + SOURCE["ort"] not in deps or "path @loader_path " not in command("otool", "-l", STAGE / LIB):
        raise ValueError("Native library must resolve the packaged ONNX Runtime")
    command("codesign", "--verify", STAGE / LIB)
    binary = digest(STAGE / LIB)
    if binary == hashes[LIB]:
        raise ValueError("Native library was not rebuilt")
    verify_api(STAGE, hashes | {LIB: binary})
    receipt = {
        "source": SOURCE, "patch": patch, "header": digest(CODE / "session.hpp"),
        "library": binary, "ort": hashes[ORT], "stock": hashes[LIB],
        "dependencies": deps.splitlines()[1:], "configure": configure, "build": compile_target,
        "compiler": command("clang++", "--version").splitlines()[0],
        "cmake": command("cmake", "--version").splitlines()[0],
        "fetch_s": fetched - start, "build_s": built - fetched,
    }
    with BUILD.open("x") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
        f.write("\n")


def verify_build():
    record = json.loads(BUILD.read_bytes())
    hashes = pinned_api()
    if (
        record["source"] != SOURCE
        or record["header"] != digest(CODE / "session.hpp")
        or record["library"] == hashes[LIB]
        or (record["stock"], record["ort"]) != (hashes[LIB], hashes[ORT])
    ):
        raise ValueError("Build identity mismatch")
    verify_api(STAGE, hashes | {LIB: record["library"]})
    return record


def select(arm, api):
    if "moonshine_voice" in sys.modules or os.environ.get("MOONSHINE_ORT_SINGLE_THREAD") is not None:
        raise RuntimeError("Expected a fresh Moonshine process with stock thread settings")
    if api.resolve(strict=True) != WHEEL.resolve(strict=True):
        raise ValueError("Expected pinned wheel path")
    root = api if SPEC["arms"][arm]["wheel"] else STAGE
    if arm == "stock":
        os.environ.pop(SETTING, None)
    else:
        os.environ[SETTING] = arm
    sys.path[:0] = [str(root), str(api)] if root != api else [str(api)]
    return root


def loaded(arm, root):
    from moonshine_voice.moonshine_api import _MoonshineLib

    lib = _MoonshineLib().lib
    if Path(lib._name).resolve(strict=True) != (root / LIB).resolve(strict=True):
        raise ValueError("Unexpected Moonshine library")
    marker = getattr(lib, "adaptive_asr_session", None)
    mode = marker() if marker is not None else None
    if mode != SPEC["arms"][arm]["marker"]:
        raise ValueError("Native session settings rejected or not applied")
    dyld = ctypes.CDLL(None)
    name = dyld._dyld_get_image_name
    name.argtypes = [ctypes.c_uint32]
    name.restype = ctypes.c_char_p
    paths = [os.fsdecode(p) for i in range(dyld._dyld_image_count()) if (p := name(i))]
    runtime = [Path(p).resolve() for p in paths if Path(p).name == SOURCE["ort"]]
    if runtime != [(root / ORT).resolve(strict=True)]:
        raise ValueError("Unexpected ONNX Runtime library")
    return {"arm": arm, "marker": mode, "library": digest(root / LIB), "ort": digest(root / ORT)}
