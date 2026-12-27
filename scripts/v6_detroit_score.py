import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from adaptive_s2s.event_evidence import alerts
from scripts import v6_continuous_delivery as delivery
from scripts import v6_continuous_score as scoring
from scripts import v6_continuous_train as fit
from scripts import v6_detroit as data
from scripts import v6_detroit_cache as cache
from scripts import v6_detroit_predict as capture
from scripts import v6_detroit_train as train
from scripts.v6_cache import digest
from scripts.v6_continuous_metrics import paired

PLAN = data.SPEC["primary"]
ARMS = data.SPEC["models"]
CUES = ("filled_pause", "laugh")
CONTRASTS = [
    PLAN["comparison"],
    *[k.split("_minus_") for k in data.SPEC["secondary"] if "_minus_" in k],
    ["wide", "small"],
    ["continued", "small"],
]
METRICS = ("matched", "exact", "ap")


def subject(y, durations, predictions):
    rows = {}
    counts = set()
    for name, x in predictions.items():
        n, value = data.matched(durations, y, x, PLAN["duration_tolerance_ticks"])
        if n == 0:
            return None
        exact, equal_value = data.matched(durations, y, x, 0)
        counts.add((n, exact))
        rows[name] = {
            "matched": value,
            "exact": equal_value,
            "ap": float(average_precision_score(y, x)),
        }
    if len(counts) != 1:
        raise ValueError("Different eligible pairs")
    n, exact = counts.pop()
    return {
        "pairs": n,
        "exact_pairs": exact,
        "lines": len(y),
        "positives": int(y.sum()),
        "scores": rows,
    }


def aggregate(subjects, contrasts):
    eligible = [s for s in subjects if s is not None]
    if not eligible:
        raise ValueError("No eligible participants")
    keys = eligible[0]["scores"].keys()
    if any(s["scores"].keys() != keys for s in eligible):
        raise ValueError("Unequal model coverage")
    results = {k: {} for k in keys}
    compares = {a + "_minus_" + b: {} for a, b in contrasts}
    exact = [s for s in eligible if s["exact_pairs"]]
    for metric in METRICS:
        rows = exact if metric == "exact" else eligible
        if not rows:
            continue
        vectors = {k: [s["scores"][k][metric] for s in rows] for k in keys}
        for k, values in vectors.items():
            results[k][metric] = float(np.mean(values))
        for a, b in contrasts:
            compares[a + "_minus_" + b][metric] = paired(
                vectors[a], vectors[b], seed=PLAN["seed"], draws=PLAN["draws"]
            )
    return {
        "eligible": len(eligible),
        "exact_eligible": len(exact),
        **{
            k: sum(s[k] for s in eligible)
            for k in ("lines", "positives", "pairs", "exact_pairs")
        },
        "scores": results,
        "contrasts": compares,
    }


def fired(p, intervals, cut):
    indices = alerts(p, cut)
    left, right = (intervals + data.LAG).T
    return indices.searchsorted(left) < indices.searchsorted(right)


def line_counts(pairs):
    actual, fired_mask = (
        np.concatenate([np.column_stack(p) for p in pairs]).astype(bool).T
    )
    found = int(np.sum(actual & fired_mask))
    total = int(fired_mask.sum())
    return {
        "lines": len(actual),
        "positives": int(actual.sum()),
        "alerts": total,
        "matched": found,
        "precision": found / total if total else None,
        "recall": found / int(actual.sum()) if actual.any() else None,
    }


def detroit():
    if json.loads(capture.LOCK.read_bytes()) != capture.receipts():
        raise ValueError("Different inputs from frozen predictions")
    rows = data.recordings()
    records = {k: train.selected(k)[1] for k in ARMS}
    counts = {cue: {model: [] for model in ARMS} for cue in CUES}
    subjects = {cue: [] for cue in CUES}
    for key, spans in data.panel().items():
        ranges, labels = spans[:, :2], spans[:, 2:]
        _, energy = cache.load_frames(key, rows[key])
        by_event = {k: {} for k in CUES}
        for name, record in records.items():
            p = capture.read(*capture.prediction(name, record, key, rows[key]))
            features = capture.line_values(p, ranges, energy)
            for i, cue in enumerate(CUES):
                source = by_event[cue]
                source[name] = features["aligned"][:, i]
                source[name + "_on_time"] = features["on_time"][:, i]
                source[name + "_shift"] = features["shift_5s"][:, i]
                for control in ("rms", "duration"):
                    source[control] = features[control]
                mask = fired(p[:, fit.CUES.index(cue)], ranges, record["cuts"][cue])
                counts[cue][name].append((labels[:, i], mask))
        for i, cue in enumerate(CUES):
            vec = by_event[cue]
            subjects[cue].append(subject(labels[:, i], vec["duration"], vec))
    pairs = CONTRASTS + [
        [k, k + suffix] for k in ARMS for suffix in ("_shift", "_on_time")
    ]
    return {
        "predictions": digest(capture.LOCK),
        "primary": PLAN,
        "interviews": len(rows),
        "hours": sum(entry["samples"] for entry in rows.values()) / 16_000 / 3600,
        "events": {cue: aggregate(subjects[cue], pairs) for cue in CUES},
        "pooled_line_alerts": {
            cue: {name: line_counts(pairs) for name, pairs in table.items()}
            for cue, table in counts.items()
        },
    }


def ami_outcome(name):
    head, record = train.selected(name)
    if name in cache.NEW:
        model, sha = cache.restore(name)
        if sha != record["encoder"]:
            raise ValueError("Mismatched encoder")
        for i, row in enumerate(train.ami.sessions("test"), 1):
            if cache.cache_hidden(name, row, model, sha):
                print(name, i, flush=True)
        del model
    test = train.tracks("test", name, record["encoder"])
    scores = fit.evaluate(head, test)
    quality = scoring.record_summary(scores, record["thresholds"], data.LAG)
    precision = {}
    for i, cue in enumerate(fit.CUES):
        cut = record["cuts"][cue]
        points = [(k, y[:, i], p[:, i]) for k, y, p in scores]
        result = delivery.summarize(points, cut, data.LAG)
        precision[cue] = {
            "cut": cut,
            "metrics": result,
            "ci95": delivery.intervals(result),
            "passes": delivery.qualifies(result),
        }
    signature = fit.fingerprint(test)
    if name not in cache.NEW:
        arm = name + "_temporal"
        control = json.loads(scoring.RESULT.read_bytes())
        frozen = json.loads(delivery.HELD.read_bytes())
        if (
            signature != control["inputs"][name]
            or quality != control["test"][arm]
            or precision != frozen["results"][arm]
        ):
            raise ValueError(f"Cannot reproduce the AMI reference {name}")
    return {"features": signature, "quality": quality, "delivery": precision}


def ami():
    outcomes = {name: ami_outcome(name) for name in ARMS}
    return {
        "lock": digest(train.LOCK),
        "script": digest(Path(__file__)),
        "arms": outcomes,
        "comparisons": {
            a + "_minus_" + b: scoring.compare(
                outcomes[a]["quality"], outcomes[b]["quality"]
            )
            for a, b in CONTRASTS
            if b in ARMS
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["ami", "detroit"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    train.verify()
    outcome = ami() if args.dataset == "ami" else detroit()
    target = data.PLAN.with_name(
        "detroit_ami.json" if args.dataset == "ami" else "detroit_test.json"
    )
    scoring.write_once(target, outcome)
    print(target, digest(target))
