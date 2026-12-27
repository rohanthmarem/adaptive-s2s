import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts import v6_packet_gate as gate
from scripts import v6_packet_train as fit
from scripts.v6_cache import cached, digest, save
from scripts.v6_continuous_data import load_signal, sessions
from scripts.v6_continuous_score import restore, write_once
from scripts.v6_continuous_train import probabilities
from scripts.v6_packet_methods import LEARNED, PLAN, STRIDE, candidate, clocks, signals

SPLITS = ("test", "sbc")


def identifier():
    return {
        "dev": digest(gate.DEVELOPMENT),
        "code": digest(Path(__file__)),
        "scoring": digest(Path("scripts/v6_packet_score.py")),
    }


def folder(arm, split):
    return gate.ROOT / arm / split


def metadata(arm, info):
    return {**identifier(), "arm": arm, "recording": info["meeting"], "ticks": info["ticks"]}


def capture(inputs, head, methods):
    table = {}
    timing = {}
    changes = signals(inputs)
    for method, settings in methods.items():
        packets = candidate(inputs, method, salience=changes.get(method), **settings)
        decoded = inputs.probabilities if method == "dense" else probabilities(head, packets.decode())
        table[method] = decoded
        table[method + "_ends"] = packets.ends.astype("i4")
        table[method + "_released"] = packets.released.astype("i4")
        timing[method] = clocks(inputs, packets)
    return table, timing


def methods_used(row):
    return {m for m in PLAN["methods"] if m not in LEARNED or m in row["methods"]}


def check(table, stats, methods, n, width):
    expected = {m + suffix for m in methods for suffix in ("", "_ends", "_released")}
    if set(table) != expected or set(stats) != methods:
        raise ValueError("Incomplete packet inventory")
    for method in methods:
        p = table[method]
        ends = table[method + "_ends"]
        release = table[method + "_released"]
        row = stats[method]
        lengths = np.diff(ends, prepend=0)
        if (
            p.shape != (n, 2)
            or not np.isfinite(p).all()
            or (p < 0).any()
            or (p > 1).any()
            or ends.ndim != 1
            or not len(ends)
            or ends.dtype.kind != "i"
            or ends[-1] != n
            or lengths.min() < 1
            or lengths.max() > 7
            or release.shape != ends.shape
            or release.dtype.kind != "i"
            or release[-1] != n - 1
            or (release < ends - 1).any()
            or (release > ends).any()
            or row["bytes"] != (2 * width + 1) * len(ends)
            or row["ticks"] != n
            or row["packets"] != len(ends)
            or not np.isfinite(row["mse"])
            or row["mse"] < 0
        ):
            raise ValueError(f"Invalid packets for {method}")
        if method in STRIDE:
            if not np.array_equal(ends[:-1], np.arange(STRIDE[method], n, STRIDE[method])):
                raise ValueError("Uniform cut schedule changed")
        else:
            windows = (ends[:-1] - 2) // 4
            if not np.array_equal(windows, np.arange(len(windows))) or 2 + 4 * len(windows) + 3 < n:
                raise ValueError("Missing or repeated routing window")
        expected_release = (
            ends - 1 if method in STRIDE and method != "uniform4_late" else np.minimum(ends, n - 1)
        )
        if not np.array_equal(release, expected_release):
            raise ValueError("Wrong packet release rule")
        waits = np.repeat(release, lengths) - np.arange(n)
        if (
            np.bincount(waits, minlength=8).tolist() != row["release_ticks"]
            or np.bincount(lengths, minlength=8)[1:].tolist() != row["widths"]
            or (method == "dense" and (len(ends) != n or row["mse"] != 0))
        ):
            raise ValueError(f"Inconsistent packet clock for {method}")


def generate(arm, record, row):
    head = restore(record)
    methods = fit.policies(arm, head, row)
    for split in SPLITS:
        for info in sessions(split):
            name = info["meeting"]
            path = folder(arm, split) / (name + ".npz")
            stats = path.with_suffix(".timing.json")
            meta = metadata(arm, info)
            if cached(path, meta) and stats.exists():
                continue
            hidden = load_signal(info, arm.split("_")[0])
            inputs = gate.signal(info, hidden, head)
            table, timing = capture(inputs, head, methods)
            check(table, timing, set(methods), len(hidden), len(head.center))
            save(path, meta, table)
            write_once(stats, timing)
            print(arm, split, name, len(hidden), len(methods), flush=True)


def seal(records, locked):
    inventory = {}
    for arm, record in records.items():
        methods = methods_used(locked[arm])
        width = len(restore(record).center)
        for split in SPLITS:
            for info in sessions(split):
                path = folder(arm, split) / (info["meeting"] + ".npz")
                stats = path.with_suffix(".timing.json")
                if not cached(path, metadata(arm, info)):
                    raise ValueError(f"Stale predictions {path}")
                timing = json.loads(stats.read_bytes())
                with np.load(path, allow_pickle=False) as table:
                    check(table, timing, methods, info["ticks"], width)
                inventory[str(path)] = digest(path)
                inventory[str(stats)] = digest(stats)
    return {"files": identifier(), "predictions": inventory}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=[*PLAN["backbones"], "freeze"])
    step = parser.parse_args().step
    torch.set_num_threads(1)
    records, locked = fit.selected()
    if step == "freeze":
        sealed = seal(records, locked)
        write_once(gate.SEALED, sealed)
        print("sealed", len(sealed["predictions"]))
    else:
        arm = step + "_" + PLAN["head"]
        generate(arm, records[arm], locked[arm])


if __name__ == "__main__":
    main()
