import os
import platform
import shutil
import subprocess
from pathlib import Path
from time import perf_counter_ns

from scripts import decode_d51
from scripts.decode_d51 import LIB, WHEEL, digest, encode, read, require, sha
from scripts.decode_d51 import build as parent

from . import API, OUTPUT, PLAN, SOURCE, result
from .hooks import attach, extend


BUILD = OUTPUT / "build"
SRC = BUILD / "src"
OBJ = BUILD / "obj"
UNIT = BUILD / "unit"
DYLIB = "libmoonshine.dylib"
OBJECT = "CMakeFiles/moonshine.dir/transcriber.cpp.o"
LINK = SOURCE / "link.json"
RECEIPT = decode_d51.OUTPUT / "verify-build/receipt.json"
PROOF = BUILD / "proof" / DYLIB


def verify_proof(path, pin):
    require(not path.is_symlink() and path.is_file() and digest(path) == pin, "changed input " + str(path))


def verify_copy(source, target, pin):
    verify_proof(source, pin)
    verify_proof(target, pin)
    require(source.stat().st_size == target.stat().st_size and not os.path.samefile(source, target), "aliased copy")


def copy(source, target):
    require(not target.exists() and source.absolute() == source.resolve()
            and target.absolute() == target.resolve() and source.is_file(), "unsafe relink path")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    target.chmod(0o500 if target.suffix == ".dylib" else 0o400)


def baseline(plan):
    lock = read(PLAN)["build"]
    require(plan["branch"]["native_parent"] == "D51" and lock["parent"] == "D51"
            and lock["link"] == digest(LINK), "different parent")
    verify_proof(RECEIPT, lock["verify_build_receipt"])
    prior = decode_d51.protocol()
    reference = decode_d51.result("verify-build")
    require(parent.verify_build(prior) == reference and prior["native"]["revision"] == lock["revision"]
            and decode_d51.result("build")["compiler"] == parent.checked("/usr/bin/c++", "--version").splitlines()[0],
            "changed parent build or compiler")
    return reference


def inputs(plan, reference, create=False):
    upstream = parent.ORIGINAL / "upstream"
    rev = plan["native"]["revision"]
    tree = parent.checked("git", "ls-tree", "-rz", rev, "core", cwd=upstream)
    require(sha(tree.encode()) == reference["snapshot"]["tree"], "source tree")
    headers = {}
    for item in tree.rstrip("\0").split("\0"):
        entry, name = item.split("\t", 1)
        path = Path(name).relative_to("core")
        if path.suffix not in {".h", ".hh", ".hpp", ".inc", ".ipp", ".inl", ".tcc"}:
            continue
        mode, kind, oid = entry.split()
        require(".." not in path.parts and kind == "blob" and mode in ("100644", "100755")
                and parent.blob(parent.SRC / path) == oid, "parent header " + name)
        headers["src/" + str(path)] = oid
    spec = read(LINK)
    paths = [*headers, "src/d51.hpp", "src/transcriber.cpp", *("obj/" + name for name in spec["objects"]),
             *spec["dependencies"]]
    receipt = {}
    for path in sorted(set(paths)):
        source, target = parent.BUILD / path, BUILD / path
        require(".." not in Path(path).parts and not Path(path).is_absolute() and
                source.absolute() == source.resolve() and target.absolute() == target.resolve()
                and source.is_file(), "invalid link input")
        pin = digest(source)
        if create:
            copy(source, target)
        verify_copy(source, target, pin)
        receipt[path] = {"bytes": source.stat().st_size, "sha256": pin}
    ort = plan["native"]["ort"]
    ort_key = f"src/third-party/onnxruntime/lib/macos/arm64/{ort}"
    require(receipt[ort_key]["sha256"] == digest(WHEEL / "moonshine_voice" / ort)
            and receipt["src/transcriber.cpp"]["sha256"] == reference["snapshot"]["instrumented"]
            and receipt["src/d51.hpp"]["sha256"] == digest(decode_d51.SOURCE / "stage.hpp"), "unverified sources")
    return receipt


def sources(create=False):
    texts = {"transcriber.cpp": attach((SRC / "transcriber.cpp").read_text()),
             "d51.hpp": extend((SRC / "d51.hpp").read_text()),
             "preview.hpp": (SOURCE / "preview.hpp").read_text()}
    if create:
        UNIT.mkdir()
    hashes = {}
    for name, text in texts.items():
        path = UNIT / name
        if create:
            path.write_text(text)
            path.chmod(0o400)
        hashes[name] = sha(text.encode())
        verify_proof(path, hashes[name])
    return hashes


def commands():
    spec = read(LINK)
    compiler = "/usr/bin/c++"
    flags = ["-arch", "arm64", "-mmacosx-version-min=15.0"]
    defines = ["-DMOONSHINE_C_API_MOONSHINE_TTS=1", "-DUTF8PROC_STATIC", "-Dmoonshine_EXPORTS"]
    includes = ["-I" + str((SRC / name).resolve()) for name in ("", *spec["includes"])]
    includes += ["-isystem", str((SRC / spec["system"]).resolve())]
    output = str((UNIT / "transcriber.cpp.o").absolute())
    compile_one = [compiler, *defines, *includes, "-O3", "-DNDEBUG", "-std=c++20", *flags, "-fPIC", "-Wall",
                   "-Wextra", "-pedantic", "-Werror", "-o", output, "-c", str((UNIT / "transcriber.cpp").absolute())]
    shared = [compiler, "-O3", "-DNDEBUG", *flags, "-dynamiclib", "-Wl,-headerpad_max_install_names",
              "-o", DYLIB, "-install_name", "@rpath/" + DYLIB]
    libs = [p[4:] if p.startswith("obj/") else str((BUILD / p).absolute()) for p in spec["dependencies"]]
    link = [*shared, *spec["objects"], "-Wl,-rpath,@loader_path", *libs]
    sign = ["/usr/bin/codesign", "--force", "--sign", "-", str((OBJ / DYLIB).absolute())]
    require(link.count(OBJECT) == 1, "transcriber translation unit")
    return [link, sign, compile_one, [output if p == OBJECT else p for p in link], sign]


def surface(plan, library):
    parent.api_pins(API, library)
    source, candidate = decode_d51.API / LIB, API / LIB
    deps = parent.checked("otool", "-L", candidate).splitlines()[1:]
    require(deps == parent.checked("otool", "-L", source).splitlines()[1:]
            and any("@rpath/" + plan["native"]["ort"] in entry for entry in deps)
            and "path @loader_path " in parent.checked("otool", "-l", candidate), "runtime dependency")
    old, new = (set(parent.checked("nm", "-gjU", target).splitlines()) for target in (source, candidate))
    added, removed = new - old, old - new
    require({name for name in added if not name.startswith("__Z")} == {"_d53_read"}
            and all(name.startswith("__Z") for name in removed)
            and {"_d51_arm", "_d51_read", "_moonshine_transcribe_stream"} <= new
            and "_d52_take" not in new, "changed C ABI")
    parent.checked("codesign", "--verify", candidate)
    return {"dependencies": deps, "added": sorted(added), "removed": sorted(removed),
            "symbols": sha(encode(sorted(new)))}


def build(plan):
    require(platform.system() == "Darwin" and platform.machine() == "arm64", "Darwin arm64 required")
    start = perf_counter_ns()
    ref = baseline(plan)
    before = inputs(plan, ref, create=True)
    steps, elapsed = commands(), []
    with (BUILD / "compile.log").open("xb") as log:
        for i, argv in enumerate(steps):
            if i == 2:
                verify_proof(OBJ / DYLIB, ref["library"])
                PROOF.parent.mkdir()
                (OBJ / DYLIB).rename(PROOF)
                delta = sources(create=True)
            begin = perf_counter_ns()
            subprocess.run(argv, check=True, cwd=OBJ, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            elapsed.append(perf_counter_ns() - begin)
    verify_proof(PROOF, ref["library"])
    require(ref == baseline(plan) and inputs(plan, ref) == before and delta == sources(), "relink input drift")
    for name in parent.api_pins(WHEEL):
        copy(OBJ / DYLIB if name == LIB else WHEEL / name, API / name)
    library = digest(API / LIB)
    require(library != ref["library"], "no candidate delta")
    return {"stock": ref["stock"], "library": library, "proof": ref["library"], "inputs": before,
            "delta": delta, "object": digest(UNIT / "transcriber.cpp.o"), "surface": surface(plan, library),
            "commands": steps, "elapsed_ns": elapsed, "log": digest(BUILD / "compile.log"),
            "setup_ns": perf_counter_ns() - start}


def verify_build(plan):
    prior = result("build")
    ref = baseline(plan)
    verify_proof(PROOF, ref["library"])
    verify_copy(OBJ / DYLIB, API / LIB, prior["library"])
    verify_proof(UNIT / "transcriber.cpp.o", prior["object"])
    require(prior["proof"] == ref["library"] != prior["library"] and prior["stock"] == ref["stock"]
            and prior["inputs"] == inputs(plan, ref) and prior["commands"] == commands() and prior["delta"] == sources()
            and prior["log"] == digest(BUILD / "compile.log") and prior["surface"] == surface(plan, prior["library"])
            and len(prior["elapsed_ns"]) == 5 and all(type(t) is int and t > 0 for t in prior["elapsed_ns"]),
            "build proof mismatch")
    return {k: prior[k] for k in ("stock", "library", "proof", "delta", "object")}
