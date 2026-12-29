from __future__ import annotations

from time import perf_counter_ns, process_time_ns

PREFIX = 64
WIDTH = 1024
LINEAR = 18
DENSE = 6
CHANNELS = 6144
TAIL = 3
PAGE = 256
CONTEXTS = (104, 128, 160)
BUDGET = LINEAR * (16 * 128 * 128 * 4 + TAIL * CHANNELS * 2) + DENSE * 2 * 2 * PREFIX * 256 * 2
RESERVE = 2 * 2**20


def release():
    import hashlib
    import json
    import platform
    import sys
    from importlib.metadata import PackageNotFoundError, distribution
    from pathlib import Path

    files = {}
    versions = {}
    proposal = Path(__file__).resolve().parents[1] / "experiments/decode/d19/proposal.json"
    reviewed = json.loads(proposal.read_bytes())["mlx_lm"]
    sources = reviewed["sha256"]
    paths = {}
    for package in ("mlx", "mlx-metal", "mlx-lm"):
        try:
            installed = distribution(package)
        except PackageNotFoundError:
            if package != "mlx-metal":
                raise
            continue
        versions[package] = installed.version
        for item in installed.files or ():
            if package == "mlx-lm":
                keep = str(item) in sources
            else:
                keep = item.suffix in {".metallib", ".so", ".dylib"} and str(item).startswith("mlx/")
            if keep:
                paths[str(item)] = installed.locate_file(item).resolve(strict=True)
                with paths[str(item)].open("rb") as stream:
                    files[str(item)] = hashlib.file_digest(stream, "sha256").hexdigest()
    if (
        not sources or versions["mlx-lm"] != reviewed["version"]
        or any(files.get(name) != digest for name, digest in sources.items())
        or not any(name.endswith(".so") and "/core" in name for name in files)
        or platform.system() != "Darwin" or platform.machine() != "arm64"
    ):
        raise ValueError("Missing native runtime sources")
    for name, path in paths.items():
        if name in sources:
            module = name.removesuffix(".py").replace("/", ".")
        elif name.endswith(".so") and name.startswith("mlx/core."):
            module = "mlx.core"
        else:
            continue
        if module in sys.modules and Path(sys.modules[module].__file__).resolve(strict=True) != path:
            raise ValueError("Loaded module differs from installed runtime")
    return dict(versions=versions, files=files, os=platform.mac_ver()[0], python=platform.python_version())


def measure(mx, pinned, emit):
    if release() != pinned or mx.default_device() != mx.gpu or not mx.metal.is_available():
        raise ValueError("Unverified MLX runtime")
    rows = []
    for n, arm in schedule():
        row = allocation(mx, n, arm)
        emit(row)
        validate(row, n, arm)
        rows.append(row)
        if len(rows) % 4 == 0:
            recovery(rows[-4:])
    return qualify(rows)


def schedule():
    return [(n, arm) for n in CONTEXTS for arm in ("original", "compact", "compact", "original")]


def validate(row, n, arm):
    if (
        (row["tokens"], row["arm"]) != (n, arm) or row["exact"] is not True
        or any(type(row[k]) is not int for k in ("retained", "released", "peak", "cpu_ns", "wall_ns"))
        or row["released"] != 0 or not 0 < row["retained"] <= row["peak"]
        or min(row["cpu_ns"], row["wall_ns"]) <= 0
    ):
        raise ValueError("Invalid allocation control")


def recovery(rows):
    a, b, c, d = rows
    physical = min(a["retained"], d["retained"]) - max(b["retained"], c["retained"])
    credit = min(physical, a["tokens"] * LINEAR * CHANNELS * 2)
    if credit < BUDGET + RESERVE:
        raise ValueError("Insufficient recoverable storage")
    return credit


def qualify(rows):
    expected = schedule()
    if len(rows) != len(expected):
        raise ValueError("Missing allocation controls")
    for row, (n, arm) in zip(rows, expected, strict=True):
        validate(row, n, arm)
    return min(recovery(rows[start:start + 4]) for start in range(0, len(rows), 4))


def materialize(mx, n, arm, i):
    past = ((mx.arange(TAIL * CHANNELS) + i) % 251).reshape(1, TAIL, CHANNELS).astype(mx.float16)
    qkv = ((mx.arange(n * CHANNELS) + TAIL * CHANNELS + i) % 251).reshape(1, n, CHANNELS).astype(mx.float16)
    mx.eval(past, qkv)
    source = mx.concatenate([past, qkv], axis=1)
    tail = mx.contiguous(source[:, -TAIL:, :])
    kept = tail if arm == "original" else mx.take(tail, mx.arange(TAIL), axis=1)
    mx.eval(kept, mx.max(source))
    return kept


def allocation(mx, n, arm):
    if (n, arm) not in schedule():
        raise ValueError("Unregistered allocation case")
    mx.synchronize()
    initial = mx.get_active_memory()
    mx.reset_peak_memory()
    start = perf_counter_ns()
    cpu = process_time_ns()
    tails = [materialize(mx, n, arm, i) for i in range(LINEAR)]
    mx.synchronize()
    retained = mx.get_active_memory() - initial
    peak = mx.get_peak_memory() - initial
    elapsed = perf_counter_ns() - start
    work = process_time_ns() - cpu
    exact = all(matches(mx, item, n, i) for i, item in enumerate(tails))
    del tails
    mx.synchronize()
    return dict(tokens=n, arm=arm, retained=retained, released=mx.get_active_memory() - initial,
                peak=peak, exact=exact, cpu_ns=work, wall_ns=elapsed)


def matches(mx, item, n, i):
    sequence = (mx.arange(TAIL * CHANNELS) + n * CHANNELS + i) % 251
    expected = sequence.astype(mx.float16).reshape(1, TAIL, CHANNELS)
    return item.dtype == mx.float16 and mx.array_equal(item.view(mx.uint16), expected.view(mx.uint16)).item()
