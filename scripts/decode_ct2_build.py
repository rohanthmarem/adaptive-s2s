from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import sysconfig
import tarfile
from pathlib import Path

from decode_ct2_guard import ROOT, WORK, isolated
from spoken_reasoning import digest, encode, sha, write_json

HERE = Path(__file__).resolve()
GUARD = HERE.with_name("decode_ct2_guard.py")
HEADER = HERE.with_name("decode_ct2_profile.h")
SOURCE = WORK / "inspect"
BUILD = WORK / "build"
OVERLAY = WORK / "overlay"
RUNTIME = WORK / "runtime"
LIBRARY = ".dylibs/libctranslate2.4.9.4.dylib"
EXTENSION = "_ext.cpython-312-darwin.so"
WHEEL = Path(sysconfig.get_path("purelib")) / "ctranslate2"
BINARY_PINS = {
    LIBRARY: "c0a36469fd97de8f66129f46edf7b0c02ecf757133c2cb0e484d491091a0f542",
    EXTENSION: "77e73915a70270070132d431e6c9f1498cece000d25937c8fc27ad7e7fad290c",
}
ARCHIVES = {
    "ct2": (
        "OpenNMT/CTranslate2",
        "b2dc7a95117021d02025914bc5d98c4692e385e5",
        "a7364d7436d34888529bdf86b96e42443965815014eeab9c23461fa6b529ae63",
        ".",
    ),
    "spdlog": (
        "gabime/spdlog",
        "27cb4c76708608465c413f6d0e6b8d99a4d84302",
        "7d512b37019b61646cd6fd1e48f52a3cf3e098f36b33ba9c059fe51301ff40b3",
        "third_party/spdlog",
    ),
    "ruy": (
        "google/ruy",
        "922de128296c181e812eba5a1038898e04b51253",
        "82b6117fff1fe4913eb57d5f9d0361f056b8207e056def318d30b1b2b1cbab21",
        "third_party/ruy",
    ),
    "cpuinfo": (
        "pytorch/cpuinfo",
        "082deffc80ce517f81dc2f3aebe6ba671fcd09c9",
        "4379348ec3127b37e854a0a66f85ea1d3c606e5f3a6dce235dc9c69ce663c026",
        "third_party/ruy/third_party/cpuinfo",
    ),
}
OPTIONS = [
    "-DCMAKE_POLICY_VERSION_MINIMUM=3.5",
    "-DCMAKE_BUILD_TYPE=Release",
    "-DBUILD_CLI=OFF",
    "-DWITH_MPS=OFF",
    "-DWITH_MKL=OFF",
    "-DWITH_ACCELERATE=ON",
    "-DOPENMP_RUNTIME=NONE",
    "-DWITH_RUY=ON",
    "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
    "-DCMAKE_OSX_ARCHITECTURES=arm64",
]
OPERATIONS = {
    "layers/whisper": "WhisperEncoder",
    "ops/conv1d": "Conv1D",
    "ops/gemm": "Gemm",
    "ops/quantize": "Quantize",
    "ops/dequantize": "DequantizeGemmOutput",
    "ops/softmax": "SoftMax",
    "ops/matmul": "MatMul",
    "ops/layer_norm": "LayerNorm",
    "ops/transpose": "Transpose",
    "cpu/primitives": "Ruy",
}


def sources():
    for name, (repo, revision, expected, dest) in ARCHIVES.items():
        archive = WORK / "downloads" / (name + ".tar.gz")
        archive.parent.mkdir(exist_ok=True, parents=True)
        if not archive.exists():
            temp = archive.with_suffix(".part")
            subprocess.run(
                [
                    "curl",
                    "-q",
                    "--proto",
                    "=https",
                    "--max-time",
                    "30",
                    "--connect-timeout",
                    "5",
                    "-fsSL",
                    f"https://codeload.github.com/{repo}/tar.gz/{revision}",
                    "-o",
                    temp,
                ],
                stdin=subprocess.DEVNULL,
                env=isolated(),
                check=True,
            )
            temp.replace(archive)
        if digest(archive) != expected:
            raise ValueError(f"Unpinned {name} source archive")
        folder = SOURCE / dest
        if not (folder / "CMakeLists.txt").exists():
            folder.mkdir(exist_ok=True, parents=True)
            subprocess.run(
                ["tar", "-xzf", archive, "-C", folder, "--strip-components", "1"],
                env=isolated(),
                stdin=subprocess.DEVNULL,
                check=True,
            )
        with tarfile.open(archive) as tree:
            for member in tree:
                if member.isfile():
                    path = folder.joinpath(*Path(member.name).parts[1:])
                    if path.is_symlink() or sha(tree.extractfile(member).read()) != digest(path):
                        raise ValueError(f"Modified {name} source {member.name}")


def instrument(text, kind):
    name = list(OPERATIONS.values())[kind]
    define = ""
    if name == "Ruy":
        define = "#define DECODE_CT2_EXPORT\n"
        before = "ruy::MulParams<std::int32_t, std::int32_t> mul_params;\n      ruy::Mul(lhs, rhs, mul_params, context, &dst);"
        after = f"""ruy::MulParams<std::int32_t, std::int32_t> mul_params;
      {{
        const int flags = transpose_a | (transpose_b << 1) | (a_is_packed << 2) | (b_is_packed << 3)
                          | ((alpha != 1.0f) << 4) | ((beta != 0.0f) << 5) | ((a_shift_compensation != nullptr) << 6);
        decode_ct2::Scope scope({kind}, m, n, k, flags);
        ruy::Mul(lhs, rhs, mul_params, context, &dst);
      }}"""
    else:
        before = 'PROFILE(_log ? "LogSoftMax" : "SoftMax");' if name == "SoftMax" else f'PROFILE("{name}");'
        after = before + f"\n      decode_ct2::Scope scope({kind});"
    if text.count(before) != 1:
        raise ValueError(f"Unknown {name} call site")
    return define + '#include "decode_ct2_profile.h"\n' + text.replace(before, after)


def update(path, text):
    if not path.exists() or path.read_text() != text:
        path.write_text(text)


def overlay():
    OVERLAY.mkdir(exist_ok=True, parents=True)
    update(OVERLAY / HEADER.name, HEADER.read_text())
    rules = ["function(decode_profile)", "get_target_property(files ctranslate2 SOURCES)"]
    local = SOURCE / "src/ops/storage_view_overlap.h"
    update(OVERLAY / local.name, local.read_text())
    generated = {str(local.relative_to(SOURCE)): digest(local)}
    for kind, source in enumerate(OPERATIONS):
        rel = f"src/{source}.cc"
        target = OVERLAY / (source.replace("/", "_") + ".cc")
        update(target, instrument((SOURCE / rel).read_text(), kind))
        generated[rel] = digest(target)
        rules.append(f'list(TRANSFORM files REPLACE "^{rel}$" "{target}")')
    rules.extend(
        [
            "set_property(TARGET ctranslate2 PROPERTY SOURCES ${files})",
            "endfunction()",
            "cmake_language(DEFER CALL decode_profile)",
            "",
        ]
    )
    update(OVERLAY / "profile.cmake", "\n".join(rules))
    return generated


def pinned_wheel():
    for rel, expected in BINARY_PINS.items():
        if digest(WHEEL / rel) != expected:
            raise ValueError(f"Unregistered {rel}")
    return {str(path.relative_to(WHEEL)): digest(path) for path in sorted(WHEEL.rglob("*.py"))}


def guarded(tag, command):
    with (WORK / "logs" / f"{tag}.txt").open("a") as stream:
        subprocess.run(
            [sys.executable, "-B", GUARD, tag, *command],
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            check=True,
        )


def compile_targets():
    commands = json.loads((BUILD / "compile_commands.json").read_text())
    targets = []
    for record in commands:
        target = Path(record["output"]).relative_to(BUILD)
        if target.parts[:2] == ("CMakeFiles", "ctranslate2.dir") and (
            not (BUILD / target).exists() or Path(record["file"]).parent == OVERLAY
        ):
            targets.append(str(target))
    if sum(Path(r["file"]).parent == OVERLAY for r in commands) != len(OPERATIONS):
        raise ValueError("Missing instrumented objects")
    return targets


def assemble(files):
    library = BUILD / Path(LIBRARY).name
    linked = subprocess.check_output(["otool", "-L", library], text=True, timeout=5)
    if "Accelerate.framework" not in linked or "Metal" in linked:
        raise ValueError("Expected CPU-only Accelerate build")
    destination = RUNTIME / "ctranslate2"
    for rel in [*files, EXTENSION, LIBRARY]:
        target = destination / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(library if rel == LIBRARY else WHEEL / rel, target)
    binaries = {rel: digest(destination / rel) for rel in BINARY_PINS}
    manifest = {
        "binaries": binaries,
        "inputs": files,
        "overlay": overlay(),
        "flags": OPTIONS,
        "compiler": subprocess.check_output(["clang++", "--version"], text=True, timeout=5).splitlines()[0],
    }
    write_json(RUNTIME / "manifest.json", manifest)
    print(encode(binaries))


def build():
    files = pinned_wheel()
    sources()
    overlay()
    (WORK / "logs").mkdir(exist_ok=True)
    guarded(
        "configure",
        [
            "cmake",
            "-G",
            "Ninja",
            "-S",
            SOURCE,
            "-B",
            BUILD,
            *OPTIONS,
            f"-DCMAKE_INSTALL_PREFIX={RUNTIME}",
            f"-DCMAKE_PROJECT_ctranslate2_INCLUDE={OVERLAY / 'profile.cmake'}",
        ],
    )
    targets = compile_targets()
    for i in range(0, len(targets), 17):
        guarded(f"compile-{i}", ["ninja", "-C", BUILD, "-j1", *targets[i : i + 17]])
    guarded("link", ["ninja", "-C", BUILD, "-j1", "ctranslate2"])
    assemble(files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "build"))
    args = parser.parse_args()
    if args.action == "build":
        build()
    else:
        sources()
        print(encode({"package": len(pinned_wheel()), "overlay": overlay()}))
