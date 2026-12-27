import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

from scripts import run_v6_nv_width as launch
from scripts import v6_nv_archive as archive
from scripts import v6_nv_extended as data
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_nv_report import compare
from scripts.v6_nv_storage import missing_count, validate

PLAN = launch.SPEC
LOCK = launch.DESIGN.with_name("nv_width_dev.json")
RESULT = launch.DESIGN.with_name("nv_width_hold.json")
FORMAT = archive.LEDGER


def splits(table, ledger, previous, *, expected_missing=0):
    if (
        ledger.ndim != 1
        or ledger.dtype not in (FORMAT, archive.AUDITED)
        or expected_missing is None
        or (expected_missing and ledger.dtype != archive.AUDITED)
    ):
        raise ValueError("Incomplete archive ledger")
    rows = ledger["row"]
    missing = archive.check_coverage(rows, len(table), expected_missing)
    if np.any(ledger["ticks"] <= 0) or (
        ledger.dtype == FORMAT
        and np.any(np.abs(ledger["ticks"] * 0.08 - table["seconds"][rows]) > 0.082)
    ):
        raise ValueError("Mismatched archive identities or durations")
    bad = (
        archive.duration_errors(ledger, table)
        if ledger.dtype == archive.AUDITED
        else ()
    )
    keep, audit = archive.exclusions(
        rows, ledger["pcm"], table, previous, duration_rows=bad, missing_rows=missing
    )
    phase = table["phase"][rows]
    outputs = {k: rows[keep & (phase == i)] for i, k in enumerate(data.PHASES)}
    if any(not len(group) for group in outputs.values()) or sum(
        map(len, outputs.values())
    ) != int(keep.sum()):
        raise ValueError("Unexpected split membership")
    return outputs, audit


def truth(table, revealed, rows):
    location = np.flatnonzero(table["phase"] == 2)
    if (
        table.dtype != revealed.dtype
        or len(location) != len(revealed)
        or np.any(table["targets"][location])
        or not np.isfinite(revealed["targets"]).all()
        or not np.isin(rows, location).all()
        or any(
            not np.array_equal(table[k][location], revealed[k])
            for k in ("show", "part", "phase", "seconds")
        )
    ):
        raise ValueError("Mismatched held observations")
    return revealed["targets"][np.searchsorted(location, rows)]


def read_prediction(path, rows):
    with np.load(path) as z:
        if set(z.files) != {"rows", "pred"} or not np.array_equal(z["rows"], rows):
            raise ValueError("Mismatched prediction order")
        values = z["pred"]
    if values.shape != (len(rows), 3) or not np.isfinite(values).all():
        raise ValueError("Invalid predictions")
    return values


def check_fits(fits, n, arms):
    epochs = PLAN["train"]["epochs"]
    steps = math.ceil(n / PLAN["train"]["batch"])
    if (
        set(fits) != set(PLAN["models"][1:])
        or len({r["batches"] for r in fits.values()}) != 1
    ):
        raise ValueError("Mismatched training sets")
    for key, fit in fits.items():
        scores = [row["dev"]["score"] for row in fit["curve"]]
        if (
            fit["name"] != key
            or not 0 < fit["trainable"] <= fit["weights"]
            or not 0 <= fit["initial_max_abs"] <= PLAN["initial_equivalence"]["atol"]
            or not re.fullmatch("[0-9a-f]{64}", fit["batches"])
            or len(scores) != epochs
            or fit["updates"] != steps * epochs
            or any(
                row["epoch"] != i or row["step"] != steps * i
                for i, row in enumerate(fit["curve"], 1)
            )
            or not np.all(np.isfinite(scores))
            or fit["best"] != max(scores)
            or fit["epoch"] != int(np.argmax(scores)) + 1
            or not math.isclose(
                fit["best"], arms[key]["score"], rel_tol=0, abs_tol=1e-8
            )
        ):
            raise ValueError("Unverified development selection")
    if fits["wide"]["weights"] <= fits["continued"]["weights"]:
        raise ValueError("Expected a wider continuation")


def compare_split(target, groups, outputs):
    spec = PLAN["evaluation"]
    return compare(
        target, groups, outputs, spec["minimum"], spec["primary"], spec["draws"]
    )


def development(job):
    if not re.fullmatch("[a-f0-9]{32}", job):
        raise ValueError("Invalid job")
    folder = launch.RUNS / job
    gpu = json.loads((folder / "request.json").read_bytes())["accelerator"]
    _, request = launch.prepare(job, gpu)
    receipt = launch.verify(folder, request)
    table = np.load(data.OUTPUT / "expanded.npy")
    validate(table, data.CONFIG["new"])
    ledger = np.load(folder / "ledger.npy")
    if ledger.dtype != archive.AUDITED:
        raise ValueError("Missing recording-level duration audit")
    members, audit = splits(
        table,
        ledger,
        np.load(data.OUTPUT / "previous.npy"),
        expected_missing=missing_count(launch.DESIGN, data.CONFIG, receipt["archives"]),
    )
    coverage = {}
    ticks = np.empty(len(table), dtype=np.int64)
    ticks[ledger["row"]] = ledger["ticks"]
    for phase, rows in members.items():
        coverage[phase] = {
            "clips": len(rows),
            "shows": len(np.unique(table["show"][rows])),
            "ticks": int(ticks[rows].sum()),
            "hours": float(table["seconds"][rows].sum() / 3600),
            "identities": hashlib.sha256(rows.astype("<i4").tobytes()).hexdigest(),
        }
    predictions = {
        label: {
            key: read_prediction(folder / f"{key}_{label}.npz", members[label])
            for key in PLAN["models"]
        }
        for label in ("dev", "hold")
    }
    dev = members["dev"]
    metrics = compare_split(
        table["targets"][dev], table["show"][dev], predictions["dev"]
    )
    fits = {
        k: json.loads((folder / f"{k}.json").read_bytes()) for k in PLAN["models"][1:]
    }
    for fit in fits.values():
        if fit.get("precision") != receipt["execution"]["amp"] or not 0 <= fit[
            "overflows"
        ] <= (
            fit["updates"] * receipt["execution"]["replay_after_nonfinite_gradients"]
        ):
            raise ValueError("Incorrect training precision or replay count")
    check_fits(fits, len(members["train"]), metrics["arms"])
    stamp = {
        "plan": digest(launch.DESIGN),
        "reader": digest(Path(__file__)),
        "methods": {
            s: digest(Path(__file__).with_name(s + ".py"))
            for s in (
                "v6_nv_report",
                "v6_nv_metrics",
                "v6_nv_extended",
                "v6_nv_archive",
                "v6_nv_storage",
            )
        },
        "coverage": coverage,
        "audit": audit,
        "receipt": receipt,
        "fits": fits,
        "phase": "dev",
        "primary": PLAN["evaluation"]["primary"],
        "supervision": PLAN["supervision"],
        "metrics": metrics,
        "live_default": False,
    }
    return stamp, table, members["hold"], predictions["hold"]


def score(job, freeze):
    stamp, table, rows, forecasts = development(job)
    if freeze:
        write_once(LOCK, stamp)
        print("dev", stamp["coverage"], stamp["metrics"]["primary"])
        return
    if not LOCK.is_file() or json.loads(LOCK.read_bytes()) != stamp:
        raise ValueError("Lock all development results before scoring")
    target = truth(table, data.collect(score=True), rows)
    metrics = compare_split(target, table["show"][rows], forecasts)
    report = {
        "phase": "hold",
        "plan": stamp["plan"],
        "lock": digest(LOCK),
        "supervision": PLAN["supervision"],
        "primary": stamp["primary"],
        "metrics": metrics,
        "live_default": False,
    }
    write_once(RESULT, report)
    print(
        "hold", {k: r["score"] for k, r in metrics["arms"].items()}, metrics["primary"]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job")
    parser.add_argument("step", choices=["freeze", "score"])
    args = parser.parse_args()
    score(args.job, args.step == "freeze")
