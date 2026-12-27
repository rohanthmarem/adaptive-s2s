import argparse
import json
import math
from pathlib import Path

import numpy as np

from scripts.run_v6_paths import CONFIG, DESIGN, STUDIES, WORK, verify
from scripts.v6_cache import digest
from scripts.v6_nv_hold import DEV, write_once
from scripts.v6_nv_report import compare, labels, validate

SLUE = DESIGN.with_name("slue_plan.json")
PLAN = json.loads(SLUE.read_bytes())["transfer"]
RESULT = DESIGN.with_name("paths_dev.json")


def select(scores):
    order = PLAN["candidates"]
    if (
        order != [CONFIG["parent"], *CONFIG["paths"]]
        or set(scores) != set(order)
        or not all(-1 <= x <= 1 for x in scores.values())
    ):
        raise ValueError(
            "Need a finite development score for each registered candidate"
        )
    return max(order, key=scores.get)


def budgets(reports):
    if (
        reports.keys() != set(CONFIG["paths"])
        or len({(x["updates"], x["trainable"]) for x in reports.values()}) != 1
        or not reports["fork"]["weights"]
        == reports["serial"]["weights"]
        > reports["joint"]["weights"]
    ):
        raise ValueError("Changed update or model budgets")


def predictions(job, outputs):
    reference = CONFIG["parent_ref"]["job"]
    prior = json.loads(DEV.read_bytes())["studies"][reference]["outputs"]
    parent = CONFIG["parent"]
    values = {}
    for name in PLAN["candidates"]:
        root, bundle = (
            (WORK / "studies" / reference, prior)
            if name == parent
            else (STUDIES / job, outputs)
        )
        path = root / (name + "_dev.npz")
        if digest(path) != bundle[path.name]:
            raise ValueError("Unexpected prediction file")
        with np.load(path) as z:
            values[name] = z["pred"]
    return values


def development(job):
    if digest(DESIGN) != PLAN["trial"] or CONFIG["prior_lock"] != PLAN["parent"]:
        raise ValueError("Protocol differs from registered transfer")
    reports, outputs = verify(job)
    budgets(reports)
    base = STUDIES / job
    request = base / "request.json"
    data = json.loads(request.read_bytes())["data"]
    target, groups, seen = labels(WORK / "packs/dev", data["dev"])
    estimates = predictions(job, outputs)
    cfg = CONFIG["evaluation"]
    summary = {
        "protocol": digest(DESIGN),
        "transfer": digest(SLUE),
        "job": job,
        "phase": "dev",
        "supervision": CONFIG["outcome"],
        "primary": cfg["primary"],
        "dimensions": ["valence", "arousal", "dominance"],
        "partition": digest(WORK / "packs/dev/index.json"),
        "request": digest(request),
        "outputs": outputs,
        "training": reports,
        "scorer": digest(Path(__file__)),
        "live_default": False,
    }
    for name, idx in (
        ("all", np.ones(len(groups), bool)),
        ("unseen_utterances", ~seen),
    ):
        result = compare(
            target[idx],
            groups[idx],
            {key: p[idx] for key, p in estimates.items()},
            cfg["minimum"],
            cfg["primary"],
            cfg["draws"],
        )
        result["fork_vs"] = result.pop("expansion_vs")
        summary[name] = result
    scores = {k: v["score"] for k, v in summary["all"]["arms"].items()}
    train = CONFIG["train"]
    steps = math.ceil(sum(s["clips"] for s in data["train"]["shards"]) / train["batch"])
    for key, row in reports.items():
        validate(
            row | {"total_steps": row["updates"]},
            digest(request),
            train["epochs"],
            steps,
            scores[key],
        )
    selected = select(scores)
    summary.update(
        selected=selected,
        selected_sha=CONFIG["parent_ref"]["sha"]
        if selected == CONFIG["parent"]
        else outputs[selected + ".pt"],
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job")
    report = development(parser.parse_args().job)
    write_once(RESULT, report)
    for mask in ("all", "unseen_utterances"):
        print(
            mask,
            {k: round(x["score"], 5) for k, x in report[mask]["arms"].items()},
            report[mask]["primary"],
        )
    print("chosen", report["selected"])
