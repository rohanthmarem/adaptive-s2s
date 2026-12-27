import argparse
import json
from pathlib import Path

import numpy as np

from scripts import run_v6_attribute_transfer as transfer
from scripts import v6_nv_hold as hold
from scripts import v6_paths_report as trial
from scripts.v6_cache import digest
from scripts.v6_nv_report import compare, labels

RESULT = trial.RESULT.with_name("paths_repeat.json")
PARENT = trial.CONFIG["parent"]
EVAL = trial.CONFIG["evaluation"]


def restore(scores, info, reference):
    center = np.asarray(info["center"], np.float32)
    scale = np.asarray(info["scale"], np.float32)
    if (
        center.shape != (3,)
        or scale.shape != (3,)
        or not np.isfinite(center).all()
        or not np.isfinite(scale).all()
        or np.any(scale <= 0)
    ):
        raise ValueError("Missing target normalization")
    outputs = {name: data * scale + center for name, data in scores.items()}
    if any(
        data.shape != reference.shape or not np.isfinite(data).all()
        for data in outputs.values()
    ):
        raise ValueError("Invalid output shape")
    diff = np.abs(outputs[PARENT] - reference)
    if not diff.max() < 1e-4:
        raise ValueError("Different frozen parent predictions")
    return outputs, {
        "max": float(diff.max()),
        "mean": float(diff.mean()),
        "count": len(diff),
    }


def comparisons(y, groups, forecasts):
    cfg = EVAL["minimum"], EVAL["draws"]
    summary = compare(y, groups, forecasts, cfg[0], EVAL["primary"], cfg[1])
    summary["fork_vs"] = summary.pop("expansion_vs")
    other = compare(y, groups, forecasts, cfg[0], ["joint", PARENT], cfg[1])
    summary["contrasts_vs_" + PARENT] = other["comparisons_vs_" + PARENT]
    return summary


def evaluate(job):
    _, hashes = transfer.verify(job)
    root = transfer.RUNS / job
    info = json.loads((root / "complete.json").read_bytes())
    choice = json.loads(trial.RESULT.read_bytes())
    index, meta = hold.inputs()
    reference = np.concatenate(
        [
            hold.load_scores(path, s["clips"], tags)
            for s, path, tags in hold.records(PARENT, index)
        ]
    )
    with np.load(root / "nv.npz") as z:
        predictions, error = restore(z, info, reference)
    target, groups, seen = labels(hold.PACK, index)
    if (
        len(np.unique(groups)) != meta["documents"]
        or seen.dtype != bool
        or int(seen.sum()) != meta["seen_unlabeled"]
    ):
        raise ValueError("Unexpected overlap counts")
    result = {
        "phase": "repeat_hold",
        "exploratory": True,
        "supervision": trial.CONFIG["outcome"],
        "data": digest(hold.PACK / "index.json"),
        "development": digest(trial.RESULT),
        "prior": digest(hold.RESULT),
        "receipt": digest(root / "complete.json"),
        "transfer": job,
        "predictions": hashes["nv.npz"],
        "program": digest(Path(__file__)),
        "selected": choice["selected"],
        "primary": EVAL["primary"],
        "dimensions": choice["dimensions"],
        "parent_parity": error,
        "live_default": False,
    }
    for key, mask in (("all", np.ones(len(seen), bool)), ("unseen_utterances", ~seen)):
        values = {name: array[mask] for name, array in predictions.items()}
        result[key] = comparisons(target[mask], groups[mask], values)
        prior = json.loads(hold.RESULT.read_bytes())[key]["arms"][PARENT]["score"]
        if abs(result[key]["arms"][PARENT]["score"] - prior) > 1e-4:
            raise ValueError("Prior recording-weighted score unavailable")
    hold.write_once(RESULT, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job")
    report = evaluate(parser.parse_args().job)
    print("parent", report["parent_parity"])
    for key in ("all", "unseen_utterances"):
        print(
            key,
            {name: round(x["score"], 5) for name, x in report[key]["arms"].items()},
            report[key]["primary"],
        )
