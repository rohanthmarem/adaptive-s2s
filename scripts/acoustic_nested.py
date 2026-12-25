import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from acoustic_control import egemaps, standardise
from probe_compare import folds

warnings.filterwarnings("ignore")


def nested(features, acoustics, labels, groups, erase, ridge=10.0, c=0.05):
    from sklearn.linear_model import LogisticRegression

    hits = np.zeros(len(labels), dtype=bool)
    for test in folds(groups):
        x_train, x_test = features[~test], features[test]
        if erase is not None:
            a_train, a_test = standardise(erase[~test], erase[test])
            a_train = np.hstack([a_train, np.ones((len(a_train), 1))])
            a_test = np.hstack([a_test, np.ones((len(a_test), 1))])
            weights = np.linalg.solve(a_train.T @ a_train + ridge * np.eye(a_train.shape[1]), a_train.T @ x_train)
            x_train, x_test = x_train - a_train @ weights, x_test - a_test @ weights
        mean, scale = x_train.mean(axis=0), x_train.std(axis=0) + 1e-6
        model = LogisticRegression(C=c, max_iter=3000).fit((x_train - mean) / scale, labels[~test])
        hits[test] = model.predict((x_test - mean) / scale) == labels[test]
    return float(hits.mean())


def analyse(args):
    manifest = json.loads((args.root / "manifest.json").read_text())
    acoustics, _ = egemaps(manifest, args.root / "egemaps.npz")
    labels = np.array([c["emotion"] for c in manifest])
    groups = np.array([c["voice"] for c in manifest])
    shuffled = acoustics[np.random.default_rng(0).permutation(len(acoustics))]
    report = {"acoustics_only": nested(acoustics, None, labels, groups, None), "chance": 1 / len(set(labels)), "models": {}}
    print(args.root, "acoustics only", report["acoustics_only"], flush=True)
    for model in args.models:
        folder = args.root / model
        if not (folder / "residual.npz").exists():
            continue
        residual = np.load(folder / "residual.npz")
        rows = []
        for layer in args.layers:
            for site in ("during", "after"):
                x = residual[site][:, layer + 1].astype(np.float64)
                if np.std(x, axis=0).max() < 1e-6:
                    continue
                row = {"layer": layer, "site": site, "raw": nested(x, None, labels, groups, None),
                       "erased": nested(x, None, labels, groups, acoustics),
                       "erased_shuffled_control": nested(x, None, labels, groups, shuffled),
                       "activations_plus_acoustics": nested(np.hstack([x, acoustics]), None, labels, groups, None)}
                rows.append(row)
                print(model, row, flush=True)
        report["models"][model] = rows
    (args.root / "acoustic_nested.json").write_text(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=["qwen3-omni", "moshi"])
    parser.add_argument("--layers", nargs="+", type=int, default=[-1, 7, 23, 31, 47])
    analyse(parser.parse_args())


if __name__ == "__main__":
    main()
