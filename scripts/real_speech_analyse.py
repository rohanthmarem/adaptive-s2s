import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import neuron_atlas
import omni_tone_analyse

BOOTSTRAPS = 2000
MODELS = ("moshi", "qwen3-omni")


def speaker_bootstrap(hits, speakers, rng, draws=BOOTSTRAPS):
    groups = [np.flatnonzero(speakers == s) for s in np.unique(speakers)]
    sums = np.array([hits[g].sum() for g in groups], dtype=float)
    sizes = np.array([len(g) for g in groups], dtype=float)
    picks = rng.integers(0, len(groups), size=(draws, len(groups)))
    estimates = sums[picks].sum(axis=1) / sizes[picks].sum(axis=1)
    return [float(hits.mean()), float(np.percentile(estimates, 2.5)), float(np.percentile(estimates, 97.5))]


def per_emotion(hits, emotions, names):
    return {name: round(float(hits[emotions == name].mean()), 3) for name in names}


def model_report(root, model, manifest, rng):
    out = root / model
    neuron_atlas.analyse(type("Args", (), {"root": root, "model": model})())
    atlas = json.loads((out / "atlas_data.json").read_text())
    clips = json.loads((out / "clips.json").read_text())
    if [c["file"] for c in clips] != [c["file"] for c in manifest]:
        raise ValueError(f"{model} clips are not in manifest order")
    residual = np.load(out / "residual.npz")
    emotions = np.array([c["emotion"] for c in manifest])
    speakers = np.array([c["voice"] for c in manifest])
    names = atlas["emotions"]
    recognised = np.array([c["human_vote"] == c["emotion"] for c in manifest])
    during = residual["during"].astype(np.float64)
    after = residual["after"].astype(np.float64)
    best = atlas["best_layer"]
    final = during.shape[1] - 1
    best_hits = neuron_atlas.held_out(during[:, best], emotions, speakers, names) == emotions
    final_after_hits = neuron_atlas.held_out(after[:, final], emotions, speakers, names) == emotions
    report = {
        "layers": final, "best_layer": best - 1,
        "probe_by_layer": [round(v, 4) for v in atlas["probe"]["by_voice"]],
        "decision_by_layer": [round(v, 4) for v in atlas["probe"]["after_by_voice"]],
        "shuffled_by_layer": [round(v, 4) for v in atlas["probe"]["floor"]],
        "probe_best": speaker_bootstrap(best_hits, speakers, rng),
        "probe_input": atlas["probe"]["by_voice"][0],
        "probe_last": atlas["probe"]["by_voice"][final],
        "decision_last": speaker_bootstrap(final_after_hits, speakers, rng),
        "shuffled_best": atlas["probe"]["floor"][best],
        "probe_best_on_human_recognised": float(best_hits[recognised].mean()),
        "probe_best_on_human_missed": float(best_hits[~recognised].mean()),
        "probe_best_per_emotion": per_emotion(best_hits, emotions, names),
        "strong_units": int(sum(sum(row) for row in atlas["counts"])),
        "strong_units_shuffled": float(sum(sum(row) for row in atlas["null_counts"])),
    }
    if "top_ids" in residual.files:
        head = omni_tone_analyse.output_head_features(residual["top_ids"], residual["top_probs"])
        head_hits = neuron_atlas.held_out(head, emotions, speakers, names) == emotions
        report["output_head"] = speaker_bootstrap(head_hits, speakers, rng)
        report["output_head_shuffled"] = omni_tone_analyse.shuffled_floor(head, emotions, speakers, names, rng)
    if "asked" in clips[0]:
        asked_hits = np.array([c["asked"] == c["emotion"] for c in clips])
        words = json.loads((out / "words_only.json").read_text())
        report["asked"] = speaker_bootstrap(asked_hits, speakers, rng)
        report["asked_per_emotion"] = per_emotion(asked_hits, emotions, names)
        report["asked_counts"] = {k: int(v) for k, v in zip(*np.unique([c["asked"] for c in clips], return_counts=True))}
        report["asked_on_human_recognised"] = float(asked_hits[recognised].mean())
        report["asked_agrees_with_human_vote"] = float(np.mean([c["asked"] == c["human_vote"] for c in clips]))
        report["words_only_asked"] = float(np.mean([words[str(c["sentence"])]["asked"] == c["emotion"] for c in clips]))
    return report


def analyse(args):
    manifest = json.loads((args.root / "manifest.json").read_text())
    rng = np.random.default_rng(0)
    emotions = np.array([c["emotion"] for c in manifest])
    speakers = np.array([c["voice"] for c in manifest])
    names = list(dict.fromkeys(emotions.tolist()))
    majority = np.array([c["human_vote"] == c["emotion"] for c in manifest])
    rater = np.array([c["human_counts"][c["emotion"]] / c["human_raters"] for c in manifest])
    summary = {
        "dataset": "CREMA-D (voice-only crowd ratings)", "clips": len(manifest), "speakers": int(len(np.unique(speakers))),
        "emotions": names, "chance": 1 / len(names),
        "human_majority": speaker_bootstrap(majority, speakers, rng),
        "human_single_rater": float(rater.mean()),
        "human_majority_per_emotion": per_emotion(majority, emotions, names),
        "human_mean_raters": float(np.mean([c["human_raters"] for c in manifest])),
    }
    for model in MODELS:
        if (args.root / model / "residual.npz").exists():
            summary[model] = model_report(args.root, model, manifest, rng)
    (args.root / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items()}, indent=1)[:6000])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT / "out/real/crema-d")
    analyse(parser.parse_args())


if __name__ == "__main__":
    main()
