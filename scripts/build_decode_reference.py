import argparse
import hashlib
import platform
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path

from inkling_decode import ARTIFACTS, REFERENCE_SERVER

COMMIT = "0b51bb2fed322bc884f96f98db340e2b0f6ea176"
SOURCE_SHA256 = "96b330bd3214bf8d6cb26d42bb667b392f80193e9bb9875579ed4246f90451a3"
PATCHED_SHA256 = "8e4edd11773e88d3587a4573c7f38e61e4d946f0897e4f454111233890371da0"
PATCH = Path(__file__).resolve().with_name("decode_nvfp4.patch")
LIBRARY = ARTIFACTS / "reference-cpu" / "libggml-cpu.1.dylib"


def verify(source, expected):
    if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected source for the {COMMIT} CPU reference build")


def compile_commands(build, directory):
    lines = subprocess.check_output(["ninja", "-C", build, "-t", "commands", "ggml-cpu"], text=True).splitlines()
    cc, link = [shlex.split(line) for line in lines if "/ggml-cpu.c.o" in line]
    if cc[0] != "/usr/bin/cc" or link[:3] != [":", "&&", "/usr/bin/c++"] or link[-2:] != ["&&", ":"]:
        raise ValueError("Expected the original Apple Clang Ninja build")
    obj = str(directory / "ggml-cpu.o")
    cc = cc[: cc.index("-MD")] + ["-o", obj, "-c", "ggml-cpu.c"]
    link = link[2:-2]
    link[link.index("-o") + 1] = str(directory / LIBRARY.name)
    link = [obj if arg.endswith("/ggml-cpu.c.o") else arg for arg in link]
    return cc, link


def build_reference():
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        raise SystemExit("This experimental reference build requires Apple Silicon.")
    build = REFERENCE_SERVER.parent.parent
    repo = build.parent
    head = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
    if head != COMMIT:
        raise ValueError(f"Expected llama.cpp {COMMIT} in {repo}")
    LIBRARY.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ARTIFACTS) as tmp:
        directory = Path(tmp)
        source = directory / "ggml-cpu.c"
        shutil.copyfile(repo / "ggml/src/ggml-cpu/ggml-cpu.c", source)
        verify(source, SOURCE_SHA256)
        subprocess.run(["patch", "-s", "-t", "-p0", "-i", PATCH], cwd=directory, check=True, stdin=subprocess.DEVNULL)
        verify(source, PATCHED_SHA256)
        cc, link = compile_commands(build, directory)
        subprocess.run(cc, cwd=directory, check=True)
        subprocess.run(link, cwd=build, check=True)
        (directory / LIBRARY.name).replace(LIBRARY)
    print(LIBRARY)


if __name__ == "__main__":
    argparse.ArgumentParser(
        description="Rebuild only the NVFP4 CPU input path for benchmark_decode.py --profile reference --staged-reference."
    ).parse_args()
    build_reference()
