import argparse
import json
import math
import time
from collections import Counter
from functools import partial

import numpy as np
import torch

from scripts import v6_delivery_data as data
from scripts import v6_delivery_infer as infer
from scripts import v6_delivery_pool as pool
from scripts import v6_delivery_probe as probe
from scripts import v6_duplicate_score as duplicate
from scripts.local_gpu import acquire_gpu

FOLDER = pool.ROOT / "requests"
SOURCES = (
    "scripts/v6_delivery_pool_grid.py",
    "scripts/v6_delivery_pool.py",
    "scripts/v6_duplicate_score.py",
)


def cross_product(prompts):
    cases = {}
    grid = []
    for prompt in prompts:
        row = []
        for tone in np.eye(probe.K):
            case = infer.request(prompt, ("requested", tone.tolist()))
            ident = infer.key(case)
            cases.setdefault(ident, case)
            row.append(ident)
        grid.append(row)
    return cases, grid


def select(grid, probabilities):
    pool.validate(probabilities)
    if len(grid) * 2 != pool.TARGET or any(
        len(row) != probe.K or len(set(row)) != probe.K for row in grid
    ):
        raise ValueError("Incomplete discrete conditions")
    choices = {name: probabilities[name].argmax(1) for name in pool.ORDER}
    return [
        {name: grid[i // 2][values[i]] for name, values in choices.items()}
        for i in range(pool.TARGET)
    ]


def reuse(cases, first, second):
    outputs = {}
    sources = {}
    for kind, prior in (("predictions", first), ("requested", second)):
        for ident in cases:
            if ident in prior and ident not in outputs:
                outputs[ident] = prior[ident]
                sources[ident] = kind
    return outputs, sources


def archive(oracle, stops):
    banks, jobs, rows, stamp = infer.plan(oracle)
    phase = infer.stage(oracle)
    folder = infer.ROOT / phase
    if stamp["stops"] != stops or json.loads((folder / "plan.json").read_bytes()) != stamp:
        raise ValueError("Original model or scoring changed")
    signature = infer.key(stamp)
    outputs = {i: infer.submit(folder, case, signature, None, stops) for i, case in jobs.items()}
    receipt = infer.record(rows, outputs, stamp) | {"design": stamp["design_hash"]}
    if receipt != data.read(phase):
        raise ValueError("Unexpected prior delivery request")
    return banks, outputs, rows


def prepare():
    probs = pool.posteriors()
    panel = infer.roster()
    render, encode, stops = data.reply.tokenizer()
    prompts = [infer.options(pair, render, encode, stops) for pair in panel]
    cases, grid = cross_product(prompts)
    assignments = select(grid, probs)
    banks, original, rows = archive(False, stops)
    _, requested, _ = archive(True, stops)
    inherited, source = reuse(cases, original, requested)
    primary = pool.SPEC["primary"]["control"]
    if any(
        selected[primary] != baseline["hard_wide"]
        for selected, baseline in zip(assignments, rows, strict=True)
    ):
        raise ValueError("The frozen 72M reference requests changed")
    baseline = [original[r["text"]] for r in rows]
    stamp = {
        "grid": infer.key(grid),
        "sources": infer.key(source),
        "counts": dict(Counter(source.values())),
        "physical": len(cases),
        "new": len(cases) - len(inherited),
        "previous_failures": sum("failure" in r for r in inherited.values()),
        "assignment": infer.key(assignments),
        "stops": stops,
        "locks": {
            name: data.ps.committed(data.receipt(name))
            for name in (
                "pool_posteriors",
                "pool_dev",
                "predictions",
                "requested",
                "test",
                "pool_plan",
                "duplicate_check",
            )
        },
        "code": data.pins(SOURCES),
    }
    return stamp, banks, cases, grid, assignments, inherited, baseline, panel


def pending(folder, stamp, cases, previous, generate=None, seconds=None):
    start = time.monotonic()
    out = previous.copy()
    fingerprint = infer.key(stamp)
    for ident, case in cases.items():
        if ident != infer.key(case):
            raise ValueError("Case identifier changed")
        if ident in previous:
            if (folder / (ident + ".start")).exists() or (folder / (ident + ".json")).exists():
                raise ValueError("A prior reservation was repeated")
            continue
        if (
            not (folder / (ident + ".start")).exists()
            and seconds is not None
            and time.monotonic() - start >= seconds
        ):
            print("partial", len(out), len(cases), flush=True)
            return None
        out[ident] = infer.submit(folder, case, fingerprint, generate, stamp["stops"])
        if seconds is not None and (len(out) - len(previous)) % 50 == 0:
            print(
                len(out) - len(previous),
                stamp["new"],
                round(time.monotonic() - start, 1),
                flush=True,
            )
    if set(out) != set(cases):
        raise ValueError("Missing discrete conditions")
    return {k: out[k] for k in cases}


def ledger(stage, seconds=None):
    if (
        stage not in ("preview", "capture", "freeze", "verify")
        or stage == "capture"
        and (seconds is None or not math.isfinite(seconds) or seconds <= 0)
    ):
        raise ValueError("Invalid grid stage or duration")
    stamp, banks, cases, grid, assignments, previous, baseline, panel = prepare()
    if stage != "verify":
        print({k: stamp[k] for k in ("physical", "new", "counts", "previous_failures")}, flush=True)
    if stage == "preview":
        return stamp
    path = FOLDER / "plan.json"
    generate = None
    if stage == "capture":
        if data.receipt("pool_grid").exists():
            raise ValueError("The response grid is frozen")
        FOLDER.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            data.ps.write_json(path, stamp)
        if any(not (FOLDER / (k + ".start")).exists() for k in cases if k not in previous):
            model = infer.reply.load_decoder("mlx")
            generate = partial(infer.generate, model, banks, stops=stamp["stops"])
    if not path.exists() or json.loads(path.read_bytes()) != stamp:
        raise ValueError("The frozen request grid changed")
    outputs = pending(
        FOLDER, stamp, cases, previous, generate, seconds if stage == "capture" else None
    )
    if outputs is None:
        return None
    every = [dict(zip(probe.NAMES, ids, strict=True)) for ids in grid for _ in range(2)]
    receipt = infer.record(
        every,
        outputs,
        stamp
        | {"logical": len(every) * len(probe.NAMES), "selected": len(every) * len(pool.ORDER)},
    )
    if stage == "capture":
        print(receipt["digest"], receipt["failures"])
        return receipt
    if stage == "freeze":
        data.seal("pool_grid", receipt)
        print(receipt["digest"], receipt["failures"])
        return receipt
    if receipt | {"design": data.ps.committed(data.DESIGN)} != data.read("pool_grid"):
        raise ValueError("Grid results changed after capture")
    all_rows = [{name: outputs[i] for name, i in row.items()} for row in every]
    views, stats = duplicate.views(all_rows, every, cases, panel, stamp["stops"])
    return views, stats, assignments, every, baseline, panel


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("preview", "capture", "freeze", "verify"))
    cli.add_argument("--seconds", type=float, default=330)
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.stage == "capture":
        with acquire_gpu("v6 pooled delivery controls"):
            ledger("capture", args.seconds)
    else:
        ledger(args.stage)
