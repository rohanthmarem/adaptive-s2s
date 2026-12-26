import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict

from benchmark_reasoning import EXPERIMENT, digest, source_hashes
from reasoning_evidence_data import PROTOCOL, datasets, manifests
from train_reasoning_tree import fit

from inkling_duplex.reasoning_evidence import predict, vectors
from inkling_duplex.reasoning_quantity import Unsupported

TRIALS = EXPERIMENT / "evidence_ranker.json"
MODES = {"bag": [(3, 3)], "blind": [(12, 6)], "factors": [(9, 4), (18, 6)], "relations": [(9, 4), (18, 6)]}


def samples(rows, mode):
    x = []
    y = []
    for r in rows:
        p = r.problem
        try:
            x.extend(vectors(p, mode))
        except Unsupported:
            if mode != "blind":
                raise
            continue
        y.extend(r.equation.edges(len(p.positions)))
    if len(x) != len(y) or len(set(y)) != 9:
        raise ValueError("Incomplete pair labels")
    return x, y


def report(rows, model, *, complete=False):
    groups = defaultdict(Counter)
    for r in rows:
        p = r.problem
        try:
            proposal = predict(p, model, complete=complete)
        except Unsupported:
            proposal = None
        keys = ["all", r.source]
        if r.equation:
            keys.extend(["aligned", "partial" if r.equation.unused(len(p.values)) else "complete"])
            if p.positions[-1] < p.query < len(p.tokens):
                keys.append("question_ablation_match")
        for k in keys:
            c = groups[k]
            c["n"] += 1
            if proposal:
                c["returned"] += 1
                c["scalar"] += proposal.value == r.record.answer
                c["verified"] += r.correct(proposal)
                c["missing_facts"] += bool(proposal.omitted)
                c["alignment"] += bool(r.equation and r.equation.indices == proposal.equation.indices)
                if min(proposal.probability, proposal.minimum) > 0.9:
                    c["high_confidence"] += 1
                    c["high_confidence_wrong"] += not r.correct(proposal)
    return groups


def select_rankers(rows, development):
    results = {}
    models = {}
    for mode, grid in MODES.items():
        x, y = samples(rows, mode)
        trials = []
        winner = None
        for alpha, minimum in grid:
            model = fit(x, y, mode, alpha, minimum)
            metrics = report(development, model)
            trials.append(
                {"alpha": alpha, "minimum": minimum, "features": len(model.weights), "development": metrics}
            )
            score = (metrics["aligned"]["verified"], metrics["partial"]["verified"], -len(model.weights))
            if not winner or score > winner[0]:
                winner = score, model, len(trials) - 1
            print(mode, alpha, len(model.weights), metrics["aligned"], metrics["partial"], flush=True)
        results[mode] = {"pair_labels": Counter(y), "trials": trials, "chosen": winner[2]}
        models[mode] = winner[1]
        del x, y
    selected = max(
        ("factors", "relations"),
        key=lambda k: results[k]["trials"][results[k]["chosen"]]["development"]["aligned"]["verified"],
    )
    results["selected"] = selected
    results["complete_only"] = report(development, models[selected], complete=True)
    return results, models


def refit(rows, reports, modes):
    for mode in modes:
        chosen = reports[mode]["trials"][reports[mode]["chosen"]]
        x, y = samples(rows, mode)
        model = fit(x, y, mode, chosen["alpha"], chosen["minimum"])
        if len(model.weights) != chosen["features"]:
            raise ValueError("Ranker changed")
        yield mode, asdict(model)
        del x, y


def main():
    import sklearn

    p = argparse.ArgumentParser()
    p.add_argument("--fetch", required=True, action="store_true")
    p.parse_args()
    data, attrition = datasets()
    results, _ = select_rankers(data["ranker"], data["development"])
    result = {
        "protocol": digest(PROTOCOL),
        "source": source_hashes(),
        "sklearn": sklearn.__version__,
        "source_counts": attrition,
        "splits": manifests(data),
        "models": results,
        "previous_failed_fit": {"mode": "blind", "alpha": 3, "minimum": 3, "error": "iteration_limit_450"},
    }
    TRIALS.write_text(json.dumps(result, sort_keys=True, allow_nan=False, indent=2) + "\n")
    print(results["selected"], results["complete_only"]["aligned"])


if __name__ == "__main__":
    main()
