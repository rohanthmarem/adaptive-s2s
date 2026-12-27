import argparse
import json
import statistics
from pathlib import Path

WORK = Path("out/encoder_v6")
REPORTS = Path("experiments/encoder_v6")
PROTOCOL = json.loads((REPORTS / "protocol.json").read_bytes())
CORPORA = ("cremad", "ravdess")


def summarize(name, row):
    family, number = name.rsplit("_", 1)
    actor = row["actor"]
    delivery = row["calibrated"]["cremad"]["listener_majority"]
    return family, {
        "seed": int(number), "epoch": row["best_epoch"], "params": row["parameters"], "sha256": row["sha"],
        "WA": statistics.mean(actor[key]["WA"] for key in CORPORA),
        "CE": statistics.mean(actor[key]["acted_ce"] for key in CORPORA),
        **{key: actor[key]["WA"] for key in CORPORA},
        "majority": delivery["accuracy"], "neutral_fp": delivery["neutral_false_positive"],
        "nonneutral_recall": delivery["nonneutral_recall"],
        "vote_ce": row["calibrated"]["cremad"]["vote_ce"],
    }


def candidates(root):
    paths = [root / "development" / "validation.json"]
    for path in sorted(root.glob("*_dev/validation.json")):
        if path.parent.name in ("initial_dev", "regular_dev"):
            continue
        report = json.loads(path.read_text())
        if "runs" in report or "base_sha" in report:
            paths.append(path)
    return paths


def entries(sources):
    groups = {}
    fingerprint = None
    for path in sources:
        output = json.loads(path.read_text())
        if output["split"] != "validation":
            raise ValueError("Select models using development scores only")
        if fingerprint not in (None, output["base_sha"]):
            raise ValueError("Mixed reference checkpoints")
        fingerprint = output["base_sha"]
        for name, detail in output["runs"].items():
            family, metrics = summarize(name, detail)
            group = groups.setdefault(family, {})
            if name in group:
                raise ValueError(f"Repeated checkpoint {name}")
            group[name] = metrics
    return fingerprint, groups


def rank(groups):
    results = {}
    required = sorted(PROTOCOL["selection"]["seeds"])
    for name, arm in groups.items():
        rows = list(arm.values())
        mean = {k: statistics.mean(r[k] for r in rows)
                for k in ("WA", "CE", "cremad", "ravdess", "majority", "neutral_fp", "nonneutral_recall", "vote_ce")}
        seeds = sorted(r["seed"] for r in rows)
        if any(r["params"] > PROTOCOL["deployment"]["max_parameters"] for r in rows):
            raise ValueError("Model exceeds streaming budget")
        best = min(arm, key=lambda n: (-arm[n]["WA"], arm[n]["CE"], n))
        results[name] = {"eligible": seeds == required, "mean": mean, "best_dev": best, "runs": arm}
    return dict(sorted(results.items(), key=lambda kv: (not kv[1]["eligible"], -kv[1]["mean"]["WA"],
                                                        kv[1]["mean"]["CE"], kv[0])))


def update(inputs, out):
    source, groups = entries(inputs)
    arms = rank(groups)
    reference = json.loads((REPORTS / "reference.json").read_text())
    if source != reference["v5"]:
        raise ValueError("Inconsistent development benchmark")
    best = next((k for k, arm in arms.items() if arm["eligible"]), None)
    for key, arm in arms.items():
        row = arm["mean"]
        print(key, "eligible" if arm["eligible"] else "pilot", *(round(row[m], 4) for m in ("cremad", "ravdess", "WA", "majority")),
              arm["best_dev"], flush=True)
    result = {"phase": "development", "v5_sha": source,
              "aggregation": "mean across the three fixed seeds, then best development checkpoint within the winning family",
              "selection_metric": "unquantized actor accuracy, equal corpus weights, then lowest cross entropy",
              "delivery_readout": "unrestricted eight-way, calibration target 70 percent votes and 30 percent actor",
              "sources": [str(p) for p in inputs], "leading_family": best, "families": arms}
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="*", type=Path)
    parser.add_argument("--out", type=Path, default=REPORTS / "development.json")
    args = parser.parse_args()
    paths = args.inputs or candidates(WORK)
    update(paths, args.out)
