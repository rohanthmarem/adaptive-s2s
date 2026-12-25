import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from moshi_tone_analyse import centroid_predict

warnings.filterwarnings("ignore")
PROSODY = ("F0semitone", "loudness", "VoicedSegments", "UnvoicedSegments", "Rate", "jitter", "shimmer", "HNR")


def egemaps(manifest, cache):
    if cache.exists():
        data = np.load(cache, allow_pickle=False)
        return data["features"], [str(n) for n in data["names"]]
    import opensmile

    smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02, feature_level=opensmile.FeatureLevel.Functionals)
    rows = []
    for index, clip in enumerate(manifest):
        rows.append(smile.process_file(clip["file"]).iloc[0].to_numpy(dtype=np.float64))
        if (index + 1) % 200 == 0:
            print(f"eGeMAPS {index + 1}/{len(manifest)}", flush=True)
    names = list(smile.feature_names)
    features = np.nan_to_num(np.stack(rows))
    np.savez(cache, features=features, names=np.array(names))
    return features, names


def standardise(train, test):
    mean, scale = train.mean(axis=0), train.std(axis=0) + 1e-6
    return (train - mean) / scale, (test - mean) / scale


def logistic_held_out(features, labels, groups, classes):
    from sklearn.linear_model import LogisticRegression

    predicted = np.empty(len(labels), dtype=object)
    for group in np.unique(groups):
        test = groups == group
        train_x, test_x = standardise(features[~test], features[test])
        model = LogisticRegression(C=0.05, max_iter=2000)
        model.fit(train_x, labels[~test])
        predicted[test] = model.predict(test_x)
    return float((predicted == labels).mean())


def centroid_held_out(features, labels, groups, classes):
    predicted = np.empty(len(labels), dtype=object)
    for group in np.unique(groups):
        test = groups == group
        predicted[test] = centroid_predict(features[~test], labels[~test], features[test], classes)
    return float((predicted == labels).mean())


def erase(activations, acoustics, groups, ridge=10.0):
    residual = np.empty_like(activations)
    explained = np.empty_like(activations)
    for group in np.unique(groups):
        test = groups == group
        a_train, a_test = standardise(acoustics[~test], acoustics[test])
        a_train = np.hstack([a_train, np.ones((len(a_train), 1))])
        a_test = np.hstack([a_test, np.ones((len(a_test), 1))])
        x_train = activations[~test]
        weights = np.linalg.solve(a_train.T @ a_train + ridge * np.eye(a_train.shape[1]), a_train.T @ x_train)
        explained[test] = a_test @ weights
        residual[test] = activations[test] - explained[test]
    return residual, explained


def leftover_acoustics(residual, acoustics, groups, columns):
    from sklearn.linear_model import Ridge

    scores = {}
    for column, name in columns:
        target = acoustics[:, column]
        predicted = np.empty(len(target))
        for group in np.unique(groups):
            test = groups == group
            train_x, test_x = standardise(residual[~test], residual[test])
            predicted[test] = Ridge(alpha=100.0).fit(train_x, target[~test]).predict(test_x)
        scores[name] = float(np.corrcoef(predicted, target)[0, 1] ** 2)
    return scores


def analyse(args):
    manifest = json.loads((args.root / "manifest.json").read_text())
    acoustics, names = egemaps(manifest, args.root / "egemaps.npz")
    labels = np.array([c["emotion"] for c in manifest])
    groups = np.array([c["voice"] for c in manifest])
    classes = list(dict.fromkeys(labels.tolist()))
    prosody = np.array([any(key in n for key in PROSODY) for n in names])
    report = {"features": len(names), "prosody_features": int(prosody.sum()), "chance": 1 / len(classes),
              "acoustic_only": {"all_88_logistic": logistic_held_out(acoustics, labels, groups, classes),
                                "all_88_centroid": centroid_held_out(acoustics, labels, groups, classes),
                                "prosody_only_logistic": logistic_held_out(acoustics[:, prosody], labels, groups, classes)},
              "models": {}}
    print("acoustic-only:", report["acoustic_only"], flush=True)
    probe_columns = [(names.index(n), n) for n in ("F0semitoneFrom27.5Hz_sma3nz_amean", "loudness_sma3_amean",
                                                    "F0semitoneFrom27.5Hz_sma3nz_stddevNorm", "VoicedSegmentsPerSec")]
    for model in args.models:
        folder = args.root / model
        if not (folder / "residual.npz").exists():
            continue
        clips = json.loads((folder / "clips.json").read_text())
        if [c["file"] for c in clips] != [c["file"] for c in manifest]:
            raise ValueError(f"{model} clips do not match the manifest")
        during = np.load(folder / "residual.npz")["during"].astype(np.float64)
        layers = sorted(set(list(range(0, during.shape[1], args.step)) + [during.shape[1] - 1]))
        rows = []
        for layer in layers:
            x = during[:, layer]
            residual, explained = erase(x, acoustics, groups)
            shuffled = acoustics[np.random.default_rng(layer).permutation(len(acoustics))]
            control, _ = erase(x, shuffled, groups)
            row = {"layer": layer - 1,
                   "erased_with_shuffled_acoustics_logistic": logistic_held_out(control, labels, groups, classes),
                   "raw_logistic": logistic_held_out(x, labels, groups, classes),
                   "erased_logistic": logistic_held_out(residual, labels, groups, classes),
                   "acoustic_part_logistic": logistic_held_out(explained, labels, groups, classes),
                   "raw_centroid": centroid_held_out(x, labels, groups, classes),
                   "erased_centroid": centroid_held_out(residual, labels, groups, classes)}
            if layer in (layers[1], layers[len(layers) // 2]):
                row["acoustics_left_r2"] = leftover_acoustics(residual, acoustics, groups, probe_columns)
                row["acoustics_before_r2"] = leftover_acoustics(x, acoustics, groups, probe_columns)
            rows.append(row)
            print(model, row, flush=True)
        report["models"][model] = rows
    (args.root / args.out_name).write_text(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT / "out/real/crema-d")
    parser.add_argument("--models", nargs="+", default=["qwen3-omni", "moshi"])
    parser.add_argument("--step", type=int, default=4)
    parser.add_argument("--out-name", default="acoustic_control.json")
    analyse(parser.parse_args())


if __name__ == "__main__":
    main()
