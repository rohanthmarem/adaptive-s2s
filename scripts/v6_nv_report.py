import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

from scripts.run_v6_colab import verify_download
from scripts.run_v6_nv import GROWTH, SPEC, WORK, sources
from scripts.v6_cache import digest
from scripts.v6_nv_metrics import by_recording, metrics


def paired(a, b, samples):
    change = a - b
    delta = change.mean(0)
    trials = change[samples].mean(1)
    lo, hi = np.quantile(trials, (.025, .975), axis=0)
    return {"delta": float(delta[:2].mean()),
            "paired95": np.quantile(trials[:, :2].mean(1), (.025, .975)).tolist(),
            "dimensions": delta.tolist(), "paired95_dimensions": np.column_stack((lo, hi)).tolist(),
            "improved": int(np.sum(change[:, :2].mean(1) > 0))}


def compare(target, groups, predictions, minimum, primary, draws):
    left, right = primary
    if left == right or not {left, right} <= predictions.keys():
        raise ValueError("Missing comparison")
    matrix = {key: by_recording(target, value, groups, minimum) for key, value in predictions.items()}
    docs = len(matrix[left])
    scores = {k: metrics(target, y, groups, minimum, matrix[k]) for k, y in predictions.items()}
    rng = np.random.default_rng(17)
    ids = rng.integers(docs, size=(draws, docs), dtype=np.int32)
    comparisons = {name: paired(matrix[name], matrix[right], ids) for name in matrix if name != right}
    return {"documents": docs, "clips": len(groups), "arms": scores, "primary": comparisons[left],
            "comparisons_vs_" + right: comparisons,
            "expansion_vs": {k: paired(matrix[left], v, ids) for k, v in matrix.items() if k not in primary}}


def validate(report, request, epochs, steps, score):
    curve = report["curve"]
    scores = [point["dev"]["score"] for point in curve]
    if (report["request"] != request or not 0 <= report["reload_error"] < 1e-5
            or len(curve) != epochs or report["total_steps"] != epochs * steps
            or any(p["epoch"] != i or p["step"] != steps * i for i, p in enumerate(curve, 1))
            or not np.isfinite(scores).all() or report["best"] != max(scores)
            or report["epoch"] != 1 + int(np.argmax(scores)) or abs(score - max(scores)) > 1e-8):
        raise ValueError("Invalid checkpoint selection or mismatched development outputs")


def join(data, outputs, stamp, estimates):
    if data.setdefault("partition", stamp) != stamp:
        raise ValueError("Different partition")
    if outputs.keys() & estimates.keys():
        raise ValueError("Unexpected repeated arm")
    outputs.update(estimates)


def labels(base, index):
    parts = []
    for r in index["shards"]:
        path = base / r["name"]
        if path.parent != base or digest(path) != r["sha"]:
            raise ValueError("Changed acoustic shard")
        with np.load(path) as z:
            parts.append((z["values"], z["groups"], z["seen"]))
    return tuple(np.concatenate(group) for group in zip(*parts, strict=True))


def verified_study(job):
    if not re.fullmatch("[a-f0-9]{32}", job):
        raise ValueError("Invalid run")
    base = WORK / "studies" / job
    verify_download(base, job)
    raw = base / "request.json"
    request = json.loads(raw.read_bytes())
    arms = request["arms"]
    data, _, shared = sources(arms)
    expected = {k: digest(v) for k, v in shared.items()}
    if request["job"] != job or request["data"] != data or request["files"] != expected:
        raise ValueError("Training inputs changed")
    outputs = json.loads((base / "complete.json").read_bytes())["outputs"]
    if set(outputs) != {k + ext for k in arms for ext in (".pt", ".json", "_dev.npz")}:
        raise ValueError("Incomplete development receipts")
    return base, data, digest(raw), outputs, arms


def development(jobs):
    evaluation = SPEC["evaluation"]
    settings = SPEC["train"]
    readings, predictions = {}, {}
    summary = {"protocol": digest(GROWTH), "phase": "dev", "supervision": "automatic",
               "primary": evaluation["primary"], "min_examples": evaluation["min_examples"],
               "draws": evaluation["draws"], "resampling": evaluation["resample"], "studies": {},
               "dimensions": ["valence", "arousal", "dominance"], "live_default": False}
    for job in jobs:
        base, data, request, outputs, arms = verified_study(job)
        stamp = digest(WORK / "packs/dev/index.json")
        if not predictions:
            target, groups, seen = labels(WORK / "packs/dev", data["dev"])
        steps = math.ceil(sum(s["clips"] for s in data["train"]["shards"]) / settings["batch"])
        summary["studies"][job] = {"request": request, "outputs": outputs}
        for key in arms:
            with np.load(base / (key + "_dev.npz")) as z:
                join(summary, predictions, stamp, {key: z["pred"]})
            readings[key] = json.loads((base / (key + ".json")).read_bytes())
    if predictions.keys() != SPEC["arms"].keys():
        raise ValueError("All podcast controls required")
    for role, mask in (("all", np.ones(len(target), bool)), ("unseen_utterances", ~seen)):
        summary[role] = compare(target[mask], groups[mask], {k: v[mask] for k, v in predictions.items()},
                                evaluation["min_examples"], evaluation["primary"], evaluation["draws"])
    for key, report in readings.items():
        file = key + ".json"
        request = next(i["request"] for i in summary["studies"].values() if file in i["outputs"])
        validate(report, request, settings["epochs"], steps, summary["all"]["arms"][key]["score"])
    summary["training"] = readings
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("jobs", nargs="+")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    results = development(args.jobs)
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    for subset in ("all", "unseen_utterances"):
        print(subset, {k: round(v["score"], 5) for k, v in results[subset]["arms"].items()},
              results[subset]["primary"])
