import argparse
import json
from pathlib import Path

import numpy as np
import torch

from adaptive_s2s import event_evidence
from adaptive_s2s.event_evidence import alerts
from scripts.v6_cache import digest
from scripts.v6_continuous_data import PLAN_PATH
from scripts.v6_continuous_metrics import combine, match, spans
from scripts.v6_continuous_score import LOCK, restore, validate_freeze, write_once
from scripts.v6_continuous_train import CUES, HEADS, evaluate, fingerprint, tracks

PLAN = PLAN_PATH.with_name("continuous_delivery_plan.json")
POLICY = json.loads(PLAN.read_bytes())
SELECTION = POLICY["selection"]
FREEZE = PLAN.with_name("continuous_delivery_dev.json")
HELD = PLAN.with_name("continuous_delivery_test.json")
GRAPH = "gamma_int8"


def measure(y, p, cut, lag):
    if len(y) != len(p):
        raise ValueError("Inconsistent event lengths")
    fired = alerts(p, cut)
    fired = fired[y[fired] >= 0]
    truth = spans(y == 1)
    positions = fired[y[fired] == 1]
    ids, index = np.unique(
        np.searchsorted(truth[:, 0], positions, side="right") - 1, return_index=True
    )
    delay = positions[index] + 1 + lag - truth[ids, 0]
    pred = spans(p >= cut) if cut is not None else np.empty((0, 2), dtype=int)
    pred = pred[pred[:, 1] - pred[:, 0] >= 2]
    pred = pred[y[pred[:, 0] + 1] >= 0]
    return {
        "valid": int((y >= 0).sum()),
        "matched": len(ids),
        "reference": len(truth),
        "predicted": len(fired),
        "delay_ticks": delay.tolist(),
        "both": len(match(truth, pred, 2)),
    }


def summarize(panel, cut, lag):
    pooled = []
    groups = {}
    for team, y, p in panel:
        counts = measure(y, p, cut, lag)
        pooled.append(counts)
        groups.setdefault(team, []).append(counts)
    report = combine(pooled)
    report["within_two_tick_both_boundaries"] = sum(r["both"] for r in pooled)
    report["by_team"] = {k: combine(rows) for k, rows in sorted(groups.items())}
    report["worst_team_precision"] = min(
        v["precision"] for v in report["by_team"].values()
    )
    return report


def qualifies(row):
    return (
        row["precision"] >= SELECTION["min_precision"]
        and row["worst_team_precision"] >= SELECTION["min_worst_team_precision"]
        and row["predicted"] >= SELECTION["min_predictions"]
        and row["false_per_minute"] <= SELECTION["max_false_per_minute"]
    )


def select(panel, lag):
    rows = {c: summarize(panel, c, lag) for c in SELECTION["cuts"]}
    eligible = [
        (row["recall"], row["precision"], c)
        for c, row in rows.items()
        if qualifies(row)
    ]
    best = max(eligible)[-1] if eligible else None
    return {
        "cut": best,
        "metrics": rows[best] if best is not None else summarize(panel, None, lag),
        "sweep": [
            [
                c,
                r["predicted"],
                r["precision"],
                r["recall"],
                r["worst_team_precision"],
                r["false_per_minute"],
            ]
            for c, r in rows.items()
        ],
    }


def intervals(report):
    rng = np.random.default_rng(20261227)
    values = list(report["by_team"].values())
    sample = rng.integers(len(values), size=(POLICY["score"]["draws"], len(values)))

    def total(k):
        return np.array([v[k] for v in values])[sample].sum(1)

    support = total("predicted")
    matched = total("matched")
    estimate = {
        "recall": matched / np.maximum(total("reference"), 1),
        "false_per_minute": (support - matched) * 750 / total("valid"),
    }
    if support.min() > 0:
        estimate["precision"] = matched / support
    return {k: np.quantile(v, [0.025, 0.975]).tolist() for k, v in estimate.items()}


def panel_for(row, split):
    dataset = tracks(split, row["arm"].split("_")[0])
    if split == "validation" and fingerprint(dataset) != row["dev"]:
        raise ValueError("Changed input features")
    return evaluate(restore(row), dataset, row["lag"])


def run(held):
    for path, sha in POLICY["inputs"].items():
        if digest(Path(path)) != sha:
            raise ValueError(f"Deployment source changed at {path}")
    payload = json.loads(LOCK.read_bytes())["arms"]
    validate_freeze(payload, HEADS)
    meta = {
        "plan": digest(PLAN),
        "calibration": digest(LOCK),
        "implementation": digest(Path(__file__)),
        "rule": digest(Path(event_evidence.__file__)),
    }
    results = {}
    if held:
        freeze = json.loads(FREEZE.read_bytes())
        if freeze["inputs"] != meta:
            raise ValueError("Deployment policy changed after calibration")
        meta["freeze"] = digest(FREEZE)
    for arm in POLICY["score"]["compare"]:
        if arm == GRAPH:
            continue
        row = payload[arm]
        scores = panel_for(row, "test" if held else "validation")
        results[arm] = {}
        for i, cue in enumerate(CUES):
            panel = [(k, y[:, i], p[:, i]) for k, y, p in scores]
            if held:
                cut = freeze["results"][arm][cue]["cut"]
                metrics = summarize(panel, cut, row["lag"])
                report = {
                    "cut": cut,
                    "metrics": metrics,
                    "ci95": intervals(metrics),
                    "passes": qualifies(metrics),
                }
            else:
                report = select(panel, row["lag"])
            results[arm][cue] = report
            m = report["metrics"]
            print(
                arm,
                cue,
                report["cut"],
                m["predicted"],
                round(m["precision"], 4),
                round(m["recall"], 4),
                flush=True,
            )
    write_once(
        HELD if held else FREEZE,
        {"inputs": meta, "graph_evaluated_separately": GRAPH, "results": results},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["freeze", "score"])
    torch.set_num_threads(1)
    run(parser.parse_args().mode == "score")
