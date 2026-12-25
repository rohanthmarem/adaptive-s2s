import argparse
import json
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")


def probe_probabilities(features, labels, groups, classes, c=0.05):
    from sklearn.linear_model import LogisticRegression

    from probe_compare import folds

    out = np.zeros((len(labels), len(classes)))
    for test in folds(groups):
        mean, scale = features[~test].mean(axis=0), features[~test].std(axis=0) + 1e-6
        model = LogisticRegression(C=c, max_iter=3000).fit((features[~test] - mean) / scale, labels[~test])
        out[test] = model.predict_proba((features[test] - mean) / scale)[:, [list(model.classes_).index(k) for k in classes]]
    return out


def confusion(predicted_distribution, labels, classes):
    matrix = np.stack([predicted_distribution[labels == k].mean(axis=0) for k in classes])
    return matrix


def analyse(args):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    manifest = json.loads((args.root / "manifest.json").read_text())
    classes = list(dict.fromkeys(c["emotion"] for c in manifest))
    labels = np.array([c["emotion"] for c in manifest])
    groups = np.array([c["voice"] for c in manifest])
    human = np.array([[c["human_counts"][k] / c["human_raters"] for k in classes] for c in manifest])
    human_confusion = confusion(human, labels, classes)
    off = ~np.eye(len(classes), dtype=bool)
    report = {"classes": classes, "human_confusion": human_confusion.round(3).tolist(), "models": {}}
    for model, layer in args.models:
        residual = np.load(args.root / model / "residual.npz")
        x = residual["during"][:, int(layer) + 1].astype(np.float64)
        probs = probe_probabilities(x, labels, groups, classes)
        model_confusion = confusion(probs, labels, classes)
        per_clip = [np.corrcoef(p, h)[0, 1] for p, h in zip(probs, human) if h.std() > 0]
        hard = np.array([c["human_vote"] != c["emotion"] for c in manifest])
        report["models"][f"{model} layer {layer}"] = {
            "confusion": model_confusion.round(3).tolist(),
            "off_diagonal_correlation_with_humans": float(np.corrcoef(model_confusion[off], human_confusion[off])[0, 1]),
            "mean_per_clip_correlation_with_vote_distribution": float(np.nanmean(per_clip)),
            "model_picks_human_majority_when_humans_were_wrong": float((np.array(classes)[probs[hard].argmax(axis=1)] ==
                                                                       np.array([c["human_vote"] for c in manifest])[hard]).mean()),
            "model_correct_when_humans_were_wrong": float((np.array(classes)[probs[hard].argmax(axis=1)] == labels[hard]).mean()),
        }
        print(model, json.dumps(report["models"][f"{model} layer {layer}"]), flush=True)
    (args.root / "human_alignment.json").write_text(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=["qwen3-omni:7", "moshi:11"])
    args = parser.parse_args()
    args.models = [m.split(":") for m in args.models]
    analyse(args)


if __name__ == "__main__":
    main()
