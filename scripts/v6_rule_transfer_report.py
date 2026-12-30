import argparse
import json
import math
import zipfile
from pathlib import Path

import numpy as np

from scripts import run_v6_rule_transfer as job
from scripts.v6_prosem import committed as pin
from scripts.v6_rav_ratings_data import committed, write_once

RESULT = job.PLAN.with_name("rule_transfer_validation.json")
SEEDS = [296311, 296312, 296313]
ARMS = {k: 3 for k in ("attention", "mean", "shuffled", "no_rule", "reader", "reader_shuffled")} | {
    k: 1 for k in ("ce", "base", "dpo")
}
STAGES = {"reader", "shuffled"}


def validate(scores):
    if set(scores) != set(ARMS) or any(
        a.shape != (ARMS[k], 1152) or a.dtype != np.float32 or not np.isfinite(a).all()
        for k, a in scores.items()
    ):
        raise ValueError("Invalid rule_transfer predictions")


def ingress(scores, maps):
    validate(scores)
    if set(maps) != {"fallback", "no_cue", "swapped"} or any(
        v.shape != (1152,) or v.dtype != np.int64 or v.min() < 0 or v.max() >= 1152
        for v in maps.values()
    ):
        raise ValueError("Invalid row lookup")
    fix, missing, swap = (maps[k] for k in ("fallback", "no_cue", "swapped"))
    tags = fix == np.arange(len(fix))
    if (
        tags.sum() != 768
        or not np.array_equal(fix[fix], fix)
        or not np.array_equal(missing[fix], missing)
        or not np.array_equal(missing[swap], missing)
        or not np.array_equal(missing[~tags], fix[~tags])
        or not np.array_equal(swap[~tags], fix[~tags])
        or np.any(swap[tags] == fix[tags])
        or not np.array_equal(swap[swap[tags]], fix[tags])
        or not np.all(tags[swap])
        or not np.all(tags[missing])
        or np.unique(missing).size != 384
        or not np.array_equal(missing[missing], missing)
    ):
        raise ValueError("Invalid private cue intervention")
    result = {k: v[:, fix] for k, v in scores.items() if k != "no_rule"}
    return result | {
        "no_rule": scores["no_rule"],
        "learned_absence": scores["attention"],
        "reader_absence": scores["reader"],
        "no_cue": scores["attention"][:, missing],
        "swapped": scores["attention"][:, swap],
    }


def timing(data):
    status = data.get("status")
    if data.get("study") != "D32b" or status not in ("passed", "parity_failed", "error"):
        raise ValueError("Unknown timing protocol")
    if status != "passed":
        if (
            not data.get("first_failure")
            or data["parity_pass"] is not False
            or data["speedup"] is not False
        ):
            raise ValueError("Invalid rejection")
        return {k: data[k] for k in ("status", "first_failure", "summary", "speedup")}
    rows = data["rows"]
    audits = data["audits"]
    if (
        len(rows) != 512
        or [v["index"] for v in audits] != [0, 1, 127, 128, 255, 256, 510, 511]
        or data["parity_pass"] is not True
        or data["first_failure"] is not None
        or data["failures"]
        or not data["identity"]
        or not all(data["identity"].values())
    ):
        raise ValueError("Incomplete timing panel")
    for group in (rows, audits):
        for i, v in enumerate(group):
            order = "AB" if group is audits or i % 2 == 0 else "BA"
            a, b = v["A_logit"], v["B_logit"]
            if (
                v["order"] != order
                or group is rows
                and v["index"] != i
                or not 0 < v["exclusive_end"] <= v["full_length"] <= 192
                or not 0 <= abs(a - b) <= 0.001
                or abs(a - b) != v["abs_logit_delta"]
                or v["action_match"] is not True
                or (a > 0) != (b > 0)
                or any(
                    type(v[k + "_ns"]) != int
                    or v[k + "_ns"] <= 0
                    or v[k + "_ask"] is not (v[k + "_logit"] > 0)
                    for k in "AB"
                )
            ):
                raise ValueError("Replayed action or time mismatch")
            if group is audits and any(
                v[k + "_logit"] != v["oracle_logit"]
                or not all(
                    v[k + "_control"][flag] is True
                    for flag in ("full_tap_exact", "metadata_exact", "logit_exact")
                )
                for k in "AB"
            ):
                raise ValueError("Failed independent tap oracle")
    summary = data["summary"]
    clocks = {k: [r[k + "_ns"] / 1e6 for r in rows] for k in "AB"}

    def quantile(v, q):
        return float(np.quantile(v, q, method="linear"))

    def same(a, b):
        return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-10)

    for k, values in clocks.items():
        stats = {
            "sum": sum(values),
            "p50": quantile(values, 0.5),
            "p95": quantile(values, 0.95),
            "max": max(values),
        }
        if any(not same(v, summary[k + "_ms"][key]) for key, v in stats.items()):
            raise ValueError("Clock summary mismatch")
    ratios = [r["A_ns"] / r["B_ns"] for r in rows]
    deltas = [(r["B_ns"] - r["A_ns"]) / 1e6 for r in rows]
    ratio = quantile(ratios, 0.5)
    faster = (
        ratio > 1
        and quantile(clocks["B"], 0.95) <= quantile(clocks["A"], 0.95)
        and sum(clocks["B"]) < sum(clocks["A"])
    )
    if (
        data["speedup"] is not faster
        or summary["completed_pairs"] != 512
        or summary["timed_calls"] != 1024
        or summary["exact_logits"] != sum(r["abs_logit_delta"] == 0 for r in rows)
        or summary["action_mismatches"] != 0
        or summary["full_tokens_per_arm"] != sum(r["full_length"] for r in rows)
        or summary["max_abs_logit_delta"] != max(r["abs_logit_delta"] for r in rows)
        or not same(ratio, summary["paired_ratio_A_over_B_p50"])
        or not same(quantile(deltas, 0.5), summary["paired_delta_ms_p50"])
        or not same(quantile(deltas, 0.95), summary["paired_delta_ms_p95"])
        or any(
            not same(quantile(ratios[i::2], 0.5), summary["paired_ratio_by_order_p50"][order])
            for i, order in enumerate(("AB", "BA"))
        )
    ):
        raise ValueError("Invalid paired summary")
    return {k: v for k, v in data.items() if k not in ("rows", "audits")}


def number(x):
    return type(x) in (float, int) and 0 <= x < math.inf


def training(panel):
    if set(panel) != STAGES:
        raise ValueError("Unmatched trained arms")
    for runs in panel.values():
        if [x["seed"] for x in runs] != SEEDS:
            raise ValueError("Incorrect seed order")
        for proof in runs:
            epochs = proof["epochs"]
            if (
                proof["pooling"] != "reader"
                or proof["reload_exact"] is not True
                or proof["steps"] != 768
                or len(epochs) != 12
                or any(
                    x["steps"] != 64
                    or x["epoch"] != n
                    or not number(x["mean_loss"])
                    or not number(x["max_grad_norm"])
                    for n, x in enumerate(epochs, 1)
                )
                or proof["max_grad_norm"] != max(x["max_grad_norm"] for x in epochs)
            ):
                raise ValueError("Invalid training receipt")


def checked(run):
    folder = job.folder(run)
    files = {"reader.pt", "outputs.npz", "timing.json"}
    if (
        folder.is_symlink()
        or {p.name for p in folder.iterdir()} != files | {"complete.json", "source.json"}
        or any(p.is_symlink() or not p.is_file() for p in folder.iterdir())
    ):
        raise ValueError("Unexpected transfer artifacts")
    meta = job.signature()
    if json.loads((folder / "source.json").read_bytes()) != meta:
        raise ValueError("Transfer input signature mismatch")
    report = json.loads((folder / "complete.json").read_bytes())
    times = report["timing"]
    if (
        report["job"] != run
        or report["study"] != job.STUDY
        or report["source"] != job.sha(folder / "source.json")
        or report["device"].find("T4") < 0
        or not report["torch"]
        or report["model_sha"] != job.BASE
        or report["unchanged"] is not True
        or report["transformers"] != meta["experiment"]["backbone"]["transformers"]
        or report["tap"] != 20
        or report["replay"] is not True
        or report["seeds"] != SEEDS
        or report["row_order"] != {k: meta["files"][k + ".npz"] for k in job.VARIANTS}
        or set(times) != {"init", "speed", "fit", *job.VARIANTS}
        or any(not number(v) or v == 0 for v in times.values())
        or not math.fsum(times.values()) <= report["seconds"] <= 5500
        or not 0 < report["peak_bytes"] <= 16 * 2**30
        or report["outputs"] != {k: job.sha(folder / k) for k in files}
    ):
        raise ValueError("Transfer worker provenance mismatch")
    training(report["training"])
    with zipfile.ZipFile(folder / "reader.pt") as z:
        if z.testzip() is not None or not any(k.endswith("/data.pkl") for k in z.namelist()):
            raise ValueError("Missing or damaged PyTorch export")
    with np.load(folder / "outputs.npz", allow_pickle=False) as z:
        if len(z.files) != len(ARMS):
            raise ValueError("Invalid score bundle")
        scores = dict(z)
    validate(scores)

    diagnostic = timing(json.loads((folder / "timing.json").read_bytes()))
    return {
        "job": run,
        "record": report,
        "speed": diagnostic,
        "reporter": pin(Path("scripts/v6_rule_transfer_report.py")),
        "scoring": pin(job.PLAN.with_name("rule_transfer_scoring_plan.json")),
        "scorer": pin(Path("scripts/v6_rule_transfer_score.py")),
        "grammar": pin(Path("scripts/v6_reversal_metrics.py")),
        "rubric": pin(job.PLAN.with_name("reversal_rubric.json")),
        "transfer_inputs": pin(job.PLAN.with_name("rule_transfer_inputs.json")),
    }, scores


def grade():
    seal = committed(job.PRED)
    matched, scores = checked(seal["job"])
    if matched != seal:
        raise ValueError("Evidence changed after transfer seal")
    from scripts import v6_rule_transfer_data as data
    from scripts import v6_rule_transfer_inputs as inputs
    from scripts import v6_rule_transfer_score as scoring

    with np.load(inputs.WORK / "lookup.npz", allow_pickle=False) as z:
        maps = dict(z)
    expected = inputs.lookup(data.blind())
    if set(expected) != set(maps) or any(
        not np.array_equal(v, maps[k]) for k, v in expected.items()
    ):
        raise ValueError("Original requests no longer match the neutral intervention")
    return {"predictions": pin(job.PRED), "result": scoring.evaluate(ingress(scores, maps))}


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze")
    mode.add_argument("--score", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        lock, _ = checked(args.freeze)
        write_once(job.PRED, lock)
        print(job.sha(job.PRED), lock["speed"]["status"])
    else:
        score = grade()
        if args.score:
            write_once(RESULT, score)
        elif committed(RESULT) != score:
            raise ValueError("Inexact transfer score replay")
        print(job.sha(RESULT), score["result"]["checks"])


if __name__ == "__main__":
    main()
