import argparse
import json
from collections import Counter
from dataclasses import asdict
from hashlib import sha256

from benchmark_reasoning import EXPERIMENT, digest, source_hashes
from reasoning_evidence_data import FIT, MODEL, PROTOCOL, SPEC, datasets, manifests
from train_reasoning_evidence import TRIALS, refit
from train_reasoning_tree import fit

from inkling_duplex.reasoning_edges import Edges
from inkling_duplex.reasoning_evidence import predict
from inkling_duplex.reasoning_quantity import Unsupported
from inkling_duplex.reasoning_reliability import evidence, scope, support

DEV = EXPERIMENT / "evidence_development.json"
COVERAGE = SPEC["selection"]["coverage_points"]
POINTS = SPEC["selection"]["probability_points"]
GRID = {
    "calibrate": [1, 8],
    "grounding": [1, 8, 32],
    "structure": [1, 8, 32],
    "joint": [1, 8, 32],
    "compact": [1, 8, 32],
}


def examples(data, model):
    rows = []
    counts = Counter(total=len(data))
    for r in data:
        try:
            scope(r.record.text, r.problem)
            y = predict(r.problem, model)
        except Unsupported as err:
            counts[str(err) or "unsupported"] += 1
            continue
        ok = r.correct(y)
        rows.append((r.problem, y, ok))
        counts["passed"] += 1
        counts["positive"] += ok
        counts["omitted"] += bool(y.omitted)
    return rows, counts


def evaluate(rows, verifier):
    ranked = [(support(p, y, verifier), ok, y) for p, y, ok in rows]
    ranked.sort(key=lambda x: -x[0])
    return ranked


def summarize(ranked):
    return {
        "returned": len(ranked),
        "correct": sum(ok for _, ok, _ in ranked),
        "wrong": sum(not ok for _, ok, _ in ranked),
        "partial": sum(bool(y.omitted) for _, _, y in ranked),
        "partial_correct": sum(ok and bool(y.omitted) for _, ok, y in ranked),
    }


def top_budget(ranked, budget):
    if not 0 < budget <= len(ranked):
        raise ValueError("Invalid coverage")
    boundary = ranked[budget - 1][0]
    above = [r for r in ranked if r[0] > boundary]
    tied = [r for r in ranked if r[0] == boundary]
    needed = budget - len(above)
    accepted = summarize(above)
    for key, count in summarize(tied).items():
        accepted[key] += round(count * needed / len(tied), 8)
    return dict(accepted, boundary_ties=len(tied), boundary_taken=needed)


def scores(ranked):
    brier = sum((x - int(ok)) ** 2 for x, ok, _ in ranked) / len(ranked)
    return {
        "brier": round(brier, 7),
        "all": summarize(ranked),
        "top": {str(k): top_budget(ranked, max(1, int(k * len(ranked)))) for k in COVERAGE},
        "above": {str(k): summarize([r for r in ranked if r[0] > k]) for k in POINTS},
    }


def run_score(metrics):
    return sum(c["correct"] / c["returned"] for c in metrics["top"].values()), -metrics["brier"]


def train_verifier(rows, mode, alpha):
    x = [evidence(p, y, mode) for p, y, _ in rows]
    labels = ["valid" if ok else "reject" for _, _, ok in rows]
    return fit(x, labels, mode, alpha, 3)


def as_json(model):
    return None if model is None else asdict(model)


def hash_model(model):
    return sha256(json.dumps(as_json(model), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def select_verifier(verifier, dev):
    trials = []
    for mode, alpha in [("baseline", 0)] + [(k, v) for k, grid in GRID.items() for v in grid]:
        model = None if mode == "baseline" else train_verifier(verifier, mode, alpha)
        metrics = scores(evaluate(dev, model))
        trials.append({"mode": mode, "alpha": alpha, "hash": hash_model(model), "metrics": metrics})
        print(
            mode,
            alpha,
            metrics["brier"],
            [r["correct"] for r in metrics["top"].values()],
            [r["wrong"] for r in metrics["above"].values()],
            flush=True,
        )
    best = max(range(len(trials)), key=lambda i: run_score(trials[i]["metrics"]))
    return {
        "trials": trials,
        "best": best,
        "objective": "sum_expected_precision_at_equal_coverage_ties_break_on_lower_brier",
        "score_ties": "uniform_fraction_of_all_examples_at_cutoff",
    }


def calibrate(ranked):
    max_error = max((x for x, ok, _ in ranked if not ok), default=0)
    threshold = max(0.70, max_error)
    accepted = [r for r in ranked if r[0] > threshold]
    measured = summarize(accepted)
    if measured["wrong"]:
        raise ValueError("Strict cutoff violated")
    enabled = len(accepted) >= SPEC["selection"]["minimum_calibrated_selections"]
    return {
        "max_error": max_error,
        "threshold": threshold if enabled else 1.0,
        "eligible": measured,
        "enabled": enabled,
        "summary": scores(ranked),
    }


def frozen_ranker(data):
    stats = json.loads(TRIALS.read_text())
    if stats["protocol"] != digest(PROTOCOL) or stats["splits"] != manifests(data):
        raise ValueError("Development partitions changed")
    models = stats["models"]
    key = models["selected"]
    return Edges(**dict(refit(data["ranker"], models, [key]))[key])


def development(data, ranker):
    verify, training = examples(data["verifier"], ranker)
    dev, development = examples(data["development"], ranker)
    result = {
        "ranker": hash_model(ranker),
        "source": source_hashes(),
        "trials": digest(TRIALS),
        "protocol": digest(PROTOCOL),
        "rows": {"training": training, "development": development},
        "selection": select_verifier(verify, dev),
    }
    print(result["rows"], "selection", result["selection"]["best"])
    DEV.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")


def export(data, ranker):
    dev = json.loads(DEV.read_text())
    if (
        hash_model(ranker) != dev["ranker"]
        or digest(TRIALS) != dev["trials"]
        or digest(PROTOCOL) != dev["protocol"]
    ):
        raise ValueError("Stale ranker")
    if any(
        dev["source"].get(name) != source_hashes()[name]
        for name in ("reasoning_reliability.py", "reasoning_evidence.py")
    ):
        raise ValueError("Changed architecture")
    choice = dev["selection"]["trials"][dev["selection"]["best"]]
    verify, _ = examples(data["verifier"], ranker)
    checker = (
        None if choice["mode"] == "baseline" else train_verifier(verify, choice["mode"], choice["alpha"])
    )
    if hash_model(checker) != choice["hash"]:
        raise ValueError("Verifier refit changed")
    calibration, counts = examples(data["calibration"], ranker)
    operating = calibrate(evaluate(calibration, checker))
    model = {
        "format": "evidence_v1",
        "ranker": asdict(ranker),
        "verifier": as_json(checker),
        "threshold": operating["threshold"],
    }
    MODEL.write_text(json.dumps(model, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n")
    report = {
        "protocol": digest(PROTOCOL),
        "development": digest(DEV),
        "trials": digest(TRIALS),
        "source": source_hashes(),
        "calibration": operating,
        "samples": counts,
        "model": digest(MODEL),
        "model_bytes": MODEL.stat().st_size,
    }
    FIT.write_text(json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(report["samples"], report["calibration"], report["model_bytes"], report["model"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true", required=True)
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    data, _ = datasets()
    (export if args.export else development)(data, frozen_ranker(data))


if __name__ == "__main__":
    main()
