import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from moshi_tone_analyse import centroid_predict

DRAWS = 5000
MODELS = ("moshi", "qwen3-omni")


def layer_hits(features, labels, groups, classes):
    hits = np.zeros((features.shape[1], len(labels)), dtype=bool)
    for layer in range(features.shape[1]):
        for group in np.unique(groups):
            test = groups == group
            predicted = centroid_predict(features[~test, layer], labels[~test], features[test, layer], classes)
            hits[layer, test] = predicted == labels[test]
    return hits


def honest_best(features, labels, groups, classes):
    hits = np.zeros(len(labels), dtype=bool)
    chosen = {}
    for group in np.unique(groups):
        test = groups == group
        inner = layer_hits(features[~test], labels[~test], groups[~test], classes).mean(axis=1)
        layer = int(np.argmax(inner))
        chosen[str(group)] = layer
        predicted = centroid_predict(features[~test, layer], labels[~test], features[test, layer], classes)
        hits[test] = predicted == labels[test]
    return hits, chosen


def cluster_bootstrap(values, clusters, rng, draws=DRAWS):
    keys = np.unique(clusters)
    sums = np.array([values[clusters == k].sum() for k in keys], dtype=float)
    sizes = np.array([(clusters == k).sum() for k in keys], dtype=float)
    picks = rng.integers(0, len(keys), size=(draws, len(keys)))
    estimates = sums[picks].sum(axis=1) / sizes[picks].sum(axis=1)
    return [float(values.mean()), float(np.percentile(estimates, 2.5)), float(np.percentile(estimates, 97.5))]


def sign_flip_p(values, clusters, rng, draws=DRAWS):
    keys = np.unique(clusters)
    sums = np.array([values[clusters == k].sum() for k in keys], dtype=float)
    observed = abs(sums.sum())
    flips = rng.choice([-1.0, 1.0], size=(draws, len(keys)))
    null = np.abs((flips * sums).sum(axis=1))
    return float((1 + (null >= observed).sum()) / (draws + 1))


def analyse(args):
    clips = None
    per_model = {}
    rng = np.random.default_rng(0)
    for model in MODELS:
        folder = args.root / model
        model_clips = json.loads((folder / "clips.json").read_text())
        if clips is None:
            clips = model_clips
        elif [c["file"] for c in model_clips] != [c["file"] for c in clips]:
            raise ValueError("models were run on different clips or in a different order")
        residual = np.load(folder / "residual.npz")
        per_model[model] = {"during": residual["during"].astype(np.float64), "after": residual["after"].astype(np.float64)}
    labels = np.array([c["emotion"] for c in clips])
    voices = np.array([c["voice"] for c in clips])
    cells = np.array([f"{c['voice']}|{c['sentence']}" for c in clips])
    classes = list(dict.fromkeys(labels.tolist()))
    summary = {"clips": len(clips), "clusters": int(len(np.unique(cells))), "chance": 1 / len(classes),
               "cluster_unit": "voice x sentence (12 clips each)", "draws": DRAWS}
    fades = {}
    for model, data in per_model.items():
        during_hits = layer_hits(data["during"], labels, voices, classes)
        after_hits = layer_hits(data["after"], labels, voices, classes)
        best_hits, chosen = honest_best(data["during"], labels, voices, classes)
        last = during_hits.shape[0] - 1
        peak = int(np.argmax(during_hits.mean(axis=1)))
        fade = best_hits.astype(float) - after_hits[last].astype(float)
        fades[model] = fade
        summary[model] = {
            "layers": last,
            "probe_by_layer": during_hits.mean(axis=1).round(4).tolist(),
            "probe_by_layer_ci": [cluster_bootstrap(h.astype(float), cells, rng, 1000)[1:] for h in during_hits],
            "best_layer_selected_on_test": peak - 1,
            "best_selected_on_test": cluster_bootstrap(during_hits[peak].astype(float), cells, rng),
            "best_selected_without_test": cluster_bootstrap(best_hits.astype(float), cells, rng),
            "layer_chosen_per_held_out_voice": {k: v - 1 for k, v in chosen.items()},
            "input_embeddings": cluster_bootstrap(during_hits[0].astype(float), cells, rng),
            "last_layer": cluster_bootstrap(during_hits[last].astype(float), cells, rng),
            "reply_point_last_layer": cluster_bootstrap(after_hits[last].astype(float), cells, rng),
            "fade_best_to_reply_point": cluster_bootstrap(fade, cells, rng),
            "fade_p": sign_flip_p(fade, cells, rng),
            "per_voice_best": {v: float(best_hits[voices == v].mean()) for v in np.unique(voices)},
        }
    difference = fades["qwen3-omni"] - fades["moshi"]
    summary["qwen_fades_more_than_moshi"] = {"difference": cluster_bootstrap(difference, cells, rng),
                                              "p": sign_flip_p(difference, cells, rng)}
    best_difference = (summary["qwen3-omni"]["best_selected_without_test"][0]
                       - summary["moshi"]["best_selected_without_test"][0])
    paired = (honest_best(per_model["qwen3-omni"]["during"], labels, voices, classes)[0].astype(float)
              - honest_best(per_model["moshi"]["during"], labels, voices, classes)[0].astype(float))
    summary["qwen_minus_moshi_best"] = {"difference": cluster_bootstrap(paired, cells, rng), "p": sign_flip_p(paired, cells, rng)}
    assert abs(summary["qwen_minus_moshi_best"]["difference"][0] - best_difference) < 1e-9
    (args.root / "stats.json").write_text(json.dumps(summary, indent=2))
    for model in MODELS:
        s = summary[model]
        print(f"{model}: best (test-picked) {s['best_selected_on_test'][0]:.3f}, best (honest) "
              f"{s['best_selected_without_test'][0]:.3f} [{s['best_selected_without_test'][1]:.3f}, {s['best_selected_without_test'][2]:.3f}], "
              f"reply point {s['reply_point_last_layer'][0]:.3f}, fade {s['fade_best_to_reply_point'][0]:.3f} p={s['fade_p']:.4f}")
    print("qwen fades more:", summary["qwen_fades_more_than_moshi"])
    print("qwen minus moshi best:", summary["qwen_minus_moshi_best"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT / "out/emotions")
    analyse(parser.parse_args())


if __name__ == "__main__":
    main()
