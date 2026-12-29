from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from importlib.machinery import PathFinder
from pathlib import Path

from scripts import decode_d19_memory as memory
from scripts.decode_d18_pilot_guard import require

PACKAGES = ("out/e2v_study/lib", "out/encoder_v6/lib", "out/encoder_v6/apple_inference/lib")
PROPOSAL = Path("experiments/decode/d19/proposal.json")
PROPOSAL_SHA = "45fa3a4ca6f8a6fa89aa18d40747d578345cf2cb4b805fa248cfd79ffac8f1c4"
ORIGINAL_SLOT = "1d1bbb0fefe7c6b8e170a20676fa13ed0def91f68777716ab33639d48d0b848c"
ORIGINAL_ATTEMPT = "e5bbf66083f09a0fb4d117b74b23ccbbe168f9edb7e7d1112dbd0744c26b8cee"
ORIGINAL_RESULT = "b76e6ce11f95b64464f6b66a7f6ac2b3dfc63707f5da6b61c6979268450dc13a"
FORBIDDEN = {"torch", "transformers", "tokenizers", "mlx_lm", "safetensors", "huggingface_hub"}
METADATA = re.compile(r"mlx(?:_metal|_lm)?-[^/]+\.dist-info/(?:METADATA|RECORD|WHEEL|top_level.txt)")
CORE = re.compile(r"mlx/core(?:\.[\w-]+)?\.so")
GATE = 22421504


def digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def paths():
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    site = Path(sys.executable).absolute().parents[1] / "lib" / version / "site-packages"
    return [*(Path(location).absolute() for location in PACKAGES), site]


class Access:
    def __init__(self, roots, reviewed, *, allow_core):
        self.stdlib = Path(os.__file__).resolve().parent
        self.system = Path("/System/Library/CoreServices/SystemVersion.plist")
        self.roots = tuple(root.resolve() for root in roots)
        self.reviewed = frozenset(reviewed)
        self.proposal = PROPOSAL.resolve()
        self.allow_core = allow_core

    def readable(self, path):
        local = Path(os.fsdecode(path)).resolve()
        if local == self.proposal or local == self.system:
            return True
        if self.stdlib in local.parents and "site-packages" not in local.parts:
            return local.suffix in {".py", ".pyc", ".so", ".dylib"}
        for root in self.roots:
            if root in local.parents:
                name = local.relative_to(root).as_posix()
                if name in self.reviewed or METADATA.fullmatch(name):
                    return True
                if name.startswith("mlx/"):
                    return local.suffix in {".so", ".dylib", ".metallib"} or (
                        self.allow_core and local.suffix in {".py", ".pyc"}
                    )
        return False

    def __call__(self, event, args):
        if event.startswith(("socket.", "subprocess.", "os.spawn", "os.exec", "os.fork", "os.posix_spawn")):
            raise PermissionError("offline")
        if event in {"os.system", "os.remove", "os.rename", "os.mkdir", "os.rmdir", "os.chmod", "os.chdir"}:
            raise PermissionError("read_only")
        if event == "import":
            module = args[0].split(".")[0]
            if module in FORBIDDEN or (not self.allow_core and module == "mlx"):
                raise PermissionError("model_import")
        if event == "open" and not isinstance(args[0], int):
            if args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
                raise PermissionError("write")
            if not self.readable(args[0]):
                raise PermissionError("outside_runtime")


def install(reviewed, *, allow_core):
    require(not FORBIDDEN.intersection(sys.modules) and "mlx" not in sys.modules, "fresh_interpreter")
    roots = paths()
    require(roots[2].is_dir() and roots[-1].is_dir(), "package_roots")
    sys.path.extend(str(p) for p in roots)
    sys.addaudithook(Access(roots, reviewed, allow_core=allow_core))


def core_path(release):
    from importlib.metadata import distribution

    keys = [name for name in release["files"] if CORE.fullmatch(name)]
    require(len(keys) == 1, "core_count")
    name = keys[0]
    expected = distribution("mlx").locate_file(name).resolve(strict=True)
    package = PathFinder.find_spec("mlx")
    require(package is not None and package.submodule_search_locations, "mlx_namespace")
    module = PathFinder.find_spec("mlx.core", package.submodule_search_locations)
    require(module is not None and module.origin and Path(module.origin).resolve(strict=True) == expected,
            "core_resolution")
    return expected


def identity():
    release = memory.release()
    selected = core_path(release)
    root = Path.cwd().resolve()
    require(root in selected.parents and all(root in p.parents for p in paths()), "release_scope")
    require(not FORBIDDEN.intersection(sys.modules) and "mlx" not in sys.modules, "metadata_only")
    packed = os.environ.get("MLX_GDN_PACKED")
    require(packed in (None, "0", "1"), "packed_switch")
    return {
        "runtime": release, "core": str(selected.relative_to(root)),
        "package_search": [str(p.relative_to(root)) for p in paths()],
        "packed": packed, "abi": sys.implementation.cache_tag,
        "environment": {key: os.environ.get(key) for key in (
            "OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "CUDA_VISIBLE_DEVICES"
        )},
    }


def verdict(rows):
    expected = memory.schedule()
    require(len(rows) in (4, 8, 12) and len(expected) == 12, "quartet_count")
    credits = []
    for index, row in enumerate(rows):
        n, arm = expected[index]
        require(set(row) == {"tokens", "arm", "exact", "retained", "released", "peak", "cpu_ns", "wall_ns"}
                and type(row["tokens"]) is int, "row_schema")
        memory.validate(row, n, arm)
        if index % 4 == 3:
            a, b, c, d = (item["retained"] for item in rows[index - 3:index + 1])
            credit = min(min(a, d) - max(b, c), 18 * n * 6144 * 2)
            credits.append(credit)
            if credit < GATE:
                require(index + 1 == len(rows), "continued_after_veto")
                return {"decision": "veto", "credits": credits, "first_unfunded_tokens": n}
    require(len(rows) == 12 and min(credits) == memory.qualify(rows), "partial_positive")
    return {"decision": "funded_prefill_only", "credits": credits, "first_unfunded_tokens": None}


def assess(mx, pinned, emit, after_row=None):
    rows = []

    def keep(row):
        emit("row", row)
        rows.append(row)
        if after_row is not None:
            after_row()

    try:
        credited = memory.measure(mx, pinned, keep)
    except ValueError as error:
        if str(error) != "Insufficient recoverable storage":
            raise
        decision = verdict(rows)
        require(decision["decision"] == "veto", "inconsistent_veto")
        return decision
    decision = verdict(rows)
    require(decision["decision"] == "funded_prefill_only" and min(decision["credits"]) == credited,
            "inconsistent_credit")
    return decision


def check_loaded(mx, pinned):
    require(Path(mx.__file__).resolve(strict=True) == Path(pinned["core"]).resolve(strict=True),
            "wrong_extension")
    require(not FORBIDDEN.intersection(sys.modules) and os.environ.get("MLX_GDN_PACKED") == pinned["packed"]
            and all(os.environ.get(k) == v for k, v in pinned["environment"].items())
            and memory.release() == pinned["runtime"], "runtime_drift")


def allocate(pinned, emit):
    require(identity() == pinned, "changed_release")
    import mlx.core as mx

    check_loaded(mx, pinned)
    return assess(mx, pinned["runtime"], emit, lambda: check_loaded(mx, pinned))
