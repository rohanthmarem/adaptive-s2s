import json
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from adaptive_s2s.tick_packets import read_by
from scripts import v6_continuous_score as base
from scripts import v6_packet_gate as gate
from scripts import v6_packet_predict as predict
from scripts import v6_packet_train as fit
from scripts.v6_cache import digest
from scripts.v6_continuous_data import sessions
from scripts.v6_continuous_train import LAG, fingerprint, tracks, validation_score
from scripts.v6_packet_methods import PLAN
from v6_spans import bounds

TICK = PLAN["chunk"]["tick_ms"]
EXTRA = PLAN["chunk"]["deadlines"]
PRIMARY = str(gate.DEADLINE)


class Timeline(NamedTuple):
    ends: np.ndarray
    released: np.ndarray


def timeline(blob, name):
    return Timeline(blob[name + "_ends"], blob[name + "_released"])


def histogram_percentile(histogram, probability):
    target = math.ceil(sum(histogram) * probability)
    return int(np.cumsum(histogram).searchsorted(target))


def combine_times(rows):
    ticks = sum(row["ticks"] for row in rows.values())
    packets = sum(row["packets"] for row in rows.values())
    size = sum(row["bytes"] for row in rows.values())
    wait = np.sum([v["release_ticks"] for v in rows.values()], axis=0).tolist()
    widths = np.sum([v["widths"] for v in rows.values()], axis=0).tolist()
    if sum(wait) != ticks or sum(widths) != packets or not ticks:
        raise ValueError("Unmatched packet timing histogram")
    return {
        "ticks": ticks,
        "packets": packets,
        "lengths": widths,
        "bytes": size,
        "bytes_per_second": size * 1000 / TICK / ticks,
        "packets_per_second": packets * 1000 / TICK / ticks,
        "mean_squared_error": sum(v["mse"] * v["ticks"] for v in rows.values()) / ticks,
        "release_ticks": wait,
        "delay_ms": {
            key: histogram_percentile(wait, q) * TICK
            for key, q in (("p50", 0.5), ("p95", 0.95), ("max", 1.0))
        },
        "by_recording": {
            k: v["packets"] * 1000 / TICK / v["ticks"] for k, v in rows.items()
        },
    }


def transfer_labels(info):
    reference = []
    path = Path(info["folder"]) / (info["meeting"] + ".jsonl")
    for line in path.read_text().splitlines():
        row = json.loads(line)
        interval = bounds(row, info["ticks"])
        if interval is not None:
            reference.append([*interval[1:], *row["labels"][:2]])
    array = np.array(reference)
    if array.ndim != 2 or array.shape[1] != 4 or not np.isin(array[:, 2:], (0, 1)).all():
        raise ValueError("Invalid Santa Barbara annotations")
    return array[:, :2].astype(int), array[:, 2:]


def segment_predictions(spans, scores, times):
    aligned = []
    delivered = []
    n_received = times.released.searchsorted(spans[:, 1], side="left")
    observed = np.concatenate(([0], times.ends))[n_received]
    for (begin, end), limit in zip(spans, observed, strict=True):
        aligned.append(base.segment_max(scores, begin, end, LAG))
        delivered.append(base.segment_max(scores, begin, min(end, limit), LAG, True))
    return {"aligned": np.stack(aligned), "delivered": np.stack(delivered)}


def transfer_summary(scored):
    if sum(len(row[1]) for row in scored) != 8780 or len(scored) != 11:
        raise ValueError("Incomplete Santa Barbara evaluation")
    values = {
        key: [
            float(average_precision_score(y, p)) if y.any() else 0.0
            for y, p in zip(truth.T, scores.T, strict=True)
        ]
        for key, truth, scores in scored
    }
    return {"by_team": values, "macro": validation_score(values)}


def verify_reference(result, original):
    difference = max(
        abs(v - w)
        for key in result["by_team"]
        for v, w in zip(result["by_team"][key], original["by_team"][key], strict=True)
    )
    if (
        result["by_team"].keys() != original["by_team"].keys()
        or difference > PLAN["reporting"]["prior_score_tolerance"]
    ):
        raise ValueError("Dense reference did not reproduce")


def score_arm(arm, split, locked, reference):
    ami = split == "test"
    methods = sorted(predict.methods_used(locked))
    times = {m: {} for m in methods}
    labels = [*map(str, EXTRA), "aligned"] if ami else ["aligned", "delivered"]
    trials = {key: {m: [] for m in methods} for key in labels}
    if ami:
        model = arm.split("_")[0]
        targets = tracks(split, model)
        if fingerprint(targets) != reference["inputs"][model]:
            raise ValueError("Modified AMI annotations")
    for i, info in enumerate(sessions(split)):
        key = info["meeting"]
        if ami:
            track = targets[i]
            if key != track.recording:
                raise ValueError("Mismatched AMI track")
            group, truth = track.team, track.target[:-LAG]
        else:
            spans, truth = transfer_labels(info)
            group = key
        path = predict.folder(arm, split) / (key + ".npz")
        timing = json.loads(path.with_suffix(".timing.json").read_bytes())
        with np.load(path, allow_pickle=False) as table:
            for method in methods:
                times[method][key] = timing[method]
                clock = timeline(table, method)
                scores = table[method]
                if ami:
                    readings = {str(d): read_by(clock, scores, d)[LAG:] for d in EXTRA}
                    readings["aligned"] = scores[LAG:]
                else:
                    readings = segment_predictions(spans, scores, clock)
                for label, p in readings.items():
                    trials[label][method].append((group, truth, p))
    summarize = gate.summarize if ami else transfer_summary
    results = {}
    for label, readings in trials.items():
        scores = {k: summarize(v) for k, v in readings.items()}
        original = reference[split][arm]
        verify_reference(scores["dense"], original if ami else original[label])
        candidate = PLAN["proposal"]
        comparisons = (
            {k: base.compare(scores[candidate], data) for k, data in scores.items() if k != candidate}
            if candidate in scores else {}
        )
        results[label] = {"scores": scores, "vs": comparisons}
        print(arm, split, label, {k: round(v["macro"], 5) for k, v in scores.items()}, flush=True)
    return {"clock": {k: combine_times(v) for k, v in times.items()}, "metrics": results}


def primary(results):
    arm = PLAN["primary_backbone"] + "_" + PLAN["head"]
    test = results[arm]["test"]
    base_method = PLAN["baseline"]
    if PLAN["proposal"] not in test["clock"]:
        return {"evaluated": False, "qualified": False, "reason": "uniform_gate"}
    effect = test["metrics"][PRIMARY]["vs"][base_method]["macro"]
    ratio = test["clock"][PLAN["proposal"]]["packets"] / test["clock"][base_method]["packets"]
    return {
        "evaluated": True,
        "comparison": [PLAN["proposal"], base_method],
        "arm": arm,
        "packet_count_ratio": ratio,
        "label_delay_ms": (LAG + gate.DEADLINE) * TICK,
        "effect": effect,
        "qualified": effect["wins"] == 5 and effect["interval"][0] > 0 and abs(ratio - 1) <= 0.001,
    }


def run():
    seal = gate.committed(gate.SEALED)
    records, locked = fit.selected()
    if predict.seal(records, locked) != seal:
        raise ValueError("Changed packet predictions")
    reference = gate.committed(base.RESULT)
    if reference["lock"] != digest(base.LOCK):
        raise ValueError("Original held results do not match the dense register")
    results = {
        arm: {s: score_arm(arm, s, row, reference) for s in predict.SPLITS}
        for arm, row in locked.items()
    }
    status = primary(results)
    base.write_once(
        gate.RESULT,
        {"lock": digest(gate.SEALED), "primary": status, "arms": results},
    )
    print(status, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    run()
