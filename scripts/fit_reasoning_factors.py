import argparse
import json
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

from benchmark_reasoning import EXPERIMENT, digest
from train_reasoning_tree import (
    FIT,
    MODEL,
    PROTOCOL,
    SOURCE,
    features,
    fit,
    score,
    training_rows,
)

from inkling_duplex.reasoning_factors import FACTORS, Factored, factor_features
from inkling_duplex.reasoning_quantity import Unsupported
from inkling_duplex.reasoning_review import ReviewModel
from inkling_duplex.reasoning_tree import label_pairs

RULE = EXPERIMENT / "tree_selection.json"


def training_views(train, dev, rule):
    controls = {}
    reports = {}
    for mode, (penalty, minimum) in rule["controls"].items():
        m = fit(*features(train, mode), mode, penalty, minimum)
        controls[mode] = m
        reports[mode] = score(dev, m.predict)
    return controls, reports


def fit_factors(train, dev, rule):
    vectors = [v for row in train for v in factor_features(row.problem)]
    labels = [op for row in train for op in label_pairs(row.tree, len(row.problem.values))]
    kinds, wholes = zip(*(FACTORS[k] for k in labels), strict=True)
    candidates = rule["factor_grid"]
    selected = rule["selected"]
    minimum = candidates["minimum_count"]
    trials = []
    model = None
    for penalty in candidates["penalties"]:
        m = Factored(
            fit(vectors, kinds, "operation", penalty, minimum),
            fit(vectors, wholes, "whole", penalty, minimum),
            fit(vectors, labels, "direct", penalty, minimum),
        )
        if penalty == selected["penalty"]:
            model = m
        for weight in candidates["weights"]:

            def predict(p, model=m, w=weight):
                return model.predict(p, w)

            trial = score(dev, predict)
            trials.append({"penalty": penalty, "weight": weight, "score": trial})
            if penalty != selected["penalty"] or weight != selected["weight"]:
                continue
            if (trial["exact"], trial["above_90"], trial["above_90_wrong"]) != (
                rule["development_exact"],
                rule["development_above_0.9"],
                rule["development_above_0.9_wrong"],
            ):
                raise ValueError("Development result changed")
    return model, trials


def calibration(model, rows, rule):
    accepted = []
    skipped = Counter()
    for row in rows:
        try:
            choice = model.propose(row.text, row.problem, calibrated=False)
        except Unsupported as e:
            skipped[str(e)] += 1
        else:
            accepted.append((choice.confidence, choice.expression == row.tree))
    cap = max((s for s, ok in accepted if not ok), default=0)
    floor = min(1, max(0.9, cap + 0.001))
    if sum(s > floor and ok for s, ok in accepted) < rule["minimum_correct_calibration_accepted"]:
        floor = 1
    thresholds = sorted({0, 0.5, 0.75, 0.85, 0.9, 0.95, 0.98, 0.99, floor})
    profile = [
        {
            "threshold": threshold,
            "accepted": sum(s > threshold for s, _ in accepted),
            "incorrect": sum(s > threshold and not ok for s, ok in accepted),
        }
        for threshold in thresholds
    ]
    return replace(model, threshold=floor), {
        "skipped": skipped,
        "rows": len(rows),
        "maximum_wrong": cap,
        "chosen_threshold": floor,
        "profile": profile,
    }


def run(args):
    import sklearn

    rule = json.loads(RULE.read_text())
    splits, skipped = training_rows()
    train, dev = splits["training"], splits["development"]
    controls, ablation = training_views(train, dev, rule)
    heads, trials = fit_factors(train, dev, rule)
    model, calibrated = calibration(ReviewModel(heads, controls, 0), splits["calibration"], rule)
    data = {"format": "arithmetic_heads_v1", **asdict(model)}
    args.model.write_text(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
    loaded = ReviewModel.load(args.model)
    for x in dev:
        if loaded.factored.predict(x.problem, 1) != heads.predict(x.problem, 1):
            raise ValueError("Serialization mismatch")
    report = {
        "asdiv": SOURCE["sha256"],
        "selection": digest(RULE),
        "protocol": digest(PROTOCOL),
        "model": digest(args.model),
        "bytes": args.model.stat().st_size,
        "sklearn": sklearn.__version__,
        "omitted": skipped,
        "training": len(train),
        "development": ablation,
        "factor_grid": trials,
        "calibration": calibrated,
    }
    args.output.write_text(json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(report["bytes"], report["model"], calibrated, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true", required=True)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--output", type=Path, default=FIT)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
