import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

warnings.filterwarnings("ignore")
FOLDS = 6


def folds(groups, count=FOLDS):
    unique = np.unique(groups)
    rng = np.random.default_rng(0)
    rng.shuffle(unique)
    return [np.isin(groups, part) for part in np.array_split(unique, min(count, len(unique)))]


def logistic_accuracy(features, labels, groups, c=0.05):
    from sklearn.linear_model import LogisticRegression

    hits = np.zeros(len(labels), dtype=bool)
    for test in folds(groups):
        mean, scale = features[~test].mean(axis=0), features[~test].std(axis=0) + 1e-6
        model = LogisticRegression(C=c, max_iter=3000).fit((features[~test] - mean) / scale, labels[~test])
        hits[test] = model.predict((features[test] - mean) / scale) == labels[test]
    return hits


def analyse(args):
    report = {}
    for model in args.models:
        folder = args.root / model
        if not (folder / "residual.npz").exists():
            continue
        clips = json.loads((folder / "clips.json").read_text())
        labels = np.array([str(c[args.label]) for c in clips])
        groups = np.array([c["voice"] for c in clips])
        residual = np.load(folder / "residual.npz")
        rows = []
        layers = residual["during"].shape[1]
        for layer in sorted(set(list(range(0, layers, args.step)) + [layers - 1])):
            row = {"layer": layer - 1}
            for site in ("during", "after"):
                x = residual[site][:, layer].astype(np.float64)
                row[site] = float(logistic_accuracy(x, labels, groups).mean()) if np.std(x, axis=0).max() > 1e-6 else None
            rows.append(row)
            print(model, row, flush=True)
        report[model] = {"chance": 1 / len(set(labels)), "folds": FOLDS, "rows": rows}
    out = args.root / ("probe_logistic.json" if args.label == "emotion" else f"probe_logistic_{args.label}.json")
    previous = json.loads(out.read_text()) if out.exists() else {}
    previous.update(report)
    out.write_text(json.dumps(previous, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=["moshi", "qwen3-omni"])
    parser.add_argument("--step", type=int, default=4)
    parser.add_argument("--label", default="emotion")
    analyse(parser.parse_args())


if __name__ == "__main__":
    main()
