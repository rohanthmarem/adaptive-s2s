import argparse
import ctypes
import json
import math
import os
from contextlib import nullcontext
from itertools import product
from pathlib import Path

from scripts import v6_apple_report as report
from scripts import v6_prosem as ps

PLAN = report.DESIGN.with_name("apple_threads_plan.json")
FOLDER = report.FOLDER / "threads2"
OUTPUT = report.DESIGN.with_name("apple_threads_dev.json")
WORKER = Path("scripts/v6_apple_threads.py")


def validate_team(requested, cap, maximum, participants):
    if (requested, cap, maximum) != (2, 2, 2) or sorted(participants) != [(0, 2), (1, 2)]:
        raise ValueError("Two OpenMP workers required")
    return 2


def check_threads():
    import torch

    if any(
        os.environ.get(v) != "2"
        for v in ("OMP_THREAD_LIMIT", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
    ):
        raise ValueError("Unexpected thread limits")
    torch.set_num_threads(report.PLAN["weights"]["torch_threads"])
    runtime = ctypes.CDLL(str(Path(torch.__file__).parent / "lib/libomp.dylib"))
    callback = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
    runtime.GOMP_parallel.argtypes = [callback, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint]
    runtime.GOMP_parallel.restype = None
    team = []

    @callback
    def record(_):
        team.append((runtime.omp_get_thread_num(), runtime.omp_get_num_threads()))

    runtime.GOMP_parallel(record, None, 0, 0)
    return validate_team(
        torch.get_num_threads(), runtime.omp_get_thread_limit(), runtime.omp_get_max_threads(), team
    )


def diagnostics(blocks):
    lost = [sum(row["reference"] is not True for row in b["rows"]) for b in blocks]
    if len(blocks) != 4:
        raise ValueError("Incomplete replay")
    if not lost[0] and not lost[3]:
        return report.summarize(blocks) | {"lost_reference": lost}
    rows = [
        b["rows"][::-1] if rev else b["rows"]
        for b, rev in zip(blocks, report.PLAN["protocol"]["reverse"], strict=True)
    ]
    identifiers = list(dict.fromkeys(r["key"] for r in rows[0]))
    order = list(product(identifiers, report.PLAN["cohort"]["controls"]))
    if len(identifiers) != report.PLAN["cohort"]["recordings"]:
        raise ValueError("Incomplete panel")
    for i, (block, batch) in enumerate(zip(blocks, rows, strict=True)):
        if (
            block["index"] != i
            or block["backend"] != report.BLOCKS[i]
            or block["stamp"] != blocks[0]["stamp"]
            or [(v["key"], v["arm"]) for v in batch] != order
            or any(
                not v["tokens"]
                or not all(math.isfinite(v[k]) and v[k] > 0 for k in ("cpu_s", "full_s", "first_s"))
                for v in batch
            )
        ):
            raise ValueError("Invalid replay")
    matched = list(zip(*rows, strict=True))
    return report.agreement(matched) | {
        "lost_reference": lost,
        "all": report.performance(matched),
        "passed": False,
        "failure": "torch_reference_drift",
    }


def pins():
    return {"protocol": ps.committed(PLAN), "worker": ps.committed(WORKER)}


def main(index):
    from scripts import v6_apple as driver
    from scripts.local_gpu import acquire_gpu

    parent = report.FOLDER
    manifest = pins()
    participants = check_threads()
    with (
        acquire_gpu("v6 Apple two thread replay")
        if report.BLOCKS[index] == "mlx"
        else nullcontext()
    ):
        try:
            report.FOLDER = FOLDER
            driver.main(index, False)
            result = report.block_path(index)
            ps.write_json(
                result.with_suffix(".team.json"),
                manifest | {"team": participants, "block": ps.digest(result)},
            )
        finally:
            report.FOLDER = parent


def score():
    manifest = pins()
    paths = [FOLDER / report.block_path(i).name for i in range(4)]
    original = [report.block_path(i) for i in range(4)]
    for path in paths:
        if json.loads(path.with_suffix(".team.json").read_bytes()) != manifest | {
            "team": 2,
            "block": ps.digest(path),
        }:
            raise ValueError("Wrong CPU replay setup")
    baseline = [json.loads(p.read_bytes()) for p in original]
    blocks = [json.loads(p.read_bytes()) for p in paths]
    stamp = blocks[0]["stamp"]
    if (
        stamp["plan"] != ps.committed(report.DESIGN)
        or any(ps.committed(Path(k)) != v for k, v in stamp["code"].items())
        or any(b["stamp"] != stamp for b in blocks + baseline)
    ):
        raise ValueError("Mismatched settings")
    limited = diagnostics(baseline)
    current = diagnostics(blocks)
    result = {
        "settings": manifest,
        "stamp": stamp,
        "blocks": [ps.digest(p) for p in paths],
        "original": [ps.digest(p) for p in original],
        "original_result": limited,
        "result": current,
        "passed": limited["passed"] and current["passed"],
    }
    ps.write_json(OUTPUT, result)
    print(
        result["passed"], limited["same_tokens"], current["same_tokens"], current["all"]["full_s"]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("index", choices=["0", "1", "2", "3", "score"])
    args = parser.parse_args()
    if args.index == "score":
        score()
    else:
        main(int(args.index))
