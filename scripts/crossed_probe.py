import argparse
import json
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")


def crossed(features, labels, speakers, sentences, folds=4, c=0.05, seed=0):
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(seed)
    speaker_parts = np.array_split(rng.permutation(np.unique(speakers)), folds)
    sentence_parts = np.array_split(rng.permutation(np.unique(sentences)), folds)
    hits, total = 0, 0
    for held_speakers in speaker_parts:
        for held_sentences in sentence_parts:
            test = np.isin(speakers, held_speakers) & np.isin(sentences, held_sentences)
            train = ~np.isin(speakers, held_speakers) & ~np.isin(sentences, held_sentences)
            mean, scale = features[train].mean(axis=0), features[train].std(axis=0) + 1e-6
            model = LogisticRegression(C=c, max_iter=3000).fit((features[train] - mean) / scale, labels[train])
            hits += int((model.predict((features[test] - mean) / scale) == labels[test]).sum())
            total += int(test.sum())
    return hits / total


def analyse(args):
    report = {}
    for model in args.models:
        folder = args.root / model
        if not (folder / "residual.npz").exists():
            continue
        clips = json.loads((folder / "clips.json").read_text())
        labels = np.array([c["emotion"] for c in clips])
        speakers = np.array([c["voice"] for c in clips])
        sentences = np.array([c["sentence"] for c in clips])
        residual = np.load(folder / "residual.npz")
        rows = []
        for layer in args.layers:
            row = {"layer": layer}
            for site in ("during", "after"):
                x = residual[site][:, layer + 1].astype(np.float64)
                row[site] = crossed(x, labels, speakers, sentences) if np.std(x, axis=0).max() > 1e-6 else None
            rows.append(row)
            print(model, row, flush=True)
        report[model] = {"chance": 1 / len(set(labels)), "rows": rows,
                         "design": "4 speaker folds x 4 sentence folds; train excludes both the test speakers and the test sentences"}
    (args.root / "crossed_probe.json").write_text(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=["qwen3-omni", "moshi"])
    parser.add_argument("--layers", nargs="+", type=int, default=[-1, 7, 23, 31])
    analyse(parser.parse_args())


if __name__ == "__main__":
    main()
