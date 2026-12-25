import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import neuron_atlas

SHUFFLES = 20


def output_head_features(top_ids, top_probs):
    vocabulary = np.unique(top_ids[:, :50])
    column = {int(t): i for i, t in enumerate(vocabulary)}
    features = np.full((len(top_ids), len(vocabulary)), 1e-9)
    for row, (ids, probs) in enumerate(zip(top_ids, top_probs)):
        for token, prob in zip(ids, probs):
            if int(token) in column:
                features[row, column[int(token)]] = prob
    return np.log(features)


def shuffled_floor(features, emotions, voices, names, rng):
    scores = []
    for _ in range(SHUFFLES):
        fake = emotions.copy()
        for voice in np.unique(voices):
            members = np.flatnonzero(voices == voice)
            fake[members] = emotions[rng.permutation(members)]
        scores.append((neuron_atlas.held_out(features, fake, voices, names) == fake).mean())
    return float(np.mean(scores)), float(np.percentile(scores, 95))


def per_emotion(hits, emotions, names):
    return {name: round(float(hits[emotions == name].mean()), 3) for name in names}


def analyse(args):
    out = args.root / args.model
    neuron_atlas.analyse(type("Args", (), {"root": args.root, "model": args.model})())
    atlas = json.loads((out / "atlas_data.json").read_text())
    clips = json.loads((out / "clips.json").read_text())
    words_only = json.loads((out / "words_only.json").read_text())
    residual = np.load(out / "residual.npz")
    emotions = np.array([c["emotion"] for c in clips])
    voices = np.array([c["voice"] for c in clips])
    names = atlas["emotions"]
    rng = np.random.default_rng(0)

    head = output_head_features(residual["top_ids"], residual["top_probs"])
    head_accuracy = float((neuron_atlas.held_out(head, emotions, voices, names) == emotions).mean())
    head_floor, head_floor95 = shuffled_floor(head, emotions, voices, names, rng)
    first_tokens = Counter(int(ids[0]) for ids in residual["top_ids"])

    asked = np.array([c["asked"] == c["emotion"] for c in clips])
    words_asked = np.array([words_only[str(c["sentence"])]["asked"] == c["emotion"] for c in clips])
    judged = np.array([c["judged"] == c["emotion"] for c in clips])
    groups = {}
    for c in clips:
        groups.setdefault((c["voice"], c["sentence"]), []).append(c["reply"])
    distinct = [len(set(replies)) for replies in groups.values()]
    same_as_words = np.mean([c["reply"] == words_only[str(c["sentence"])]["reply"] for c in clips])

    probe = atlas["probe"]
    best = atlas["best_layer"]
    final = len(probe["by_voice"]) - 1
    summary = {
        "clips": len(clips), "emotions": names, "voices": atlas["voices"], "chance": atlas["chance"],
        "layers": final,
        "probe_best_layer": best - 1, "probe_held_out_voice": probe["by_voice"][best],
        "probe_held_out_sentence": probe["by_sentence"][best], "probe_shuffled": probe["floor"][best],
        "probe_input_embeddings": probe["by_voice"][0],
        "decision_point_best": max(probe["after_by_voice"]),
        "decision_point_final_layer": probe["after_by_voice"][final],
        "output_head": head_accuracy, "output_head_shuffled_mean": head_floor, "output_head_shuffled_95": head_floor95,
        "distinct_first_tokens": len(first_tokens),
        "asked_accuracy": float(asked.mean()), "asked_per_emotion": per_emotion(asked, emotions, names),
        "asked_counts": Counter(c["asked"] for c in clips),
        "words_only_asked_accuracy": float(words_asked.mean()),
        "reply_judged_accuracy": float(judged.mean()), "reply_judged_per_emotion": per_emotion(judged, emotions, names),
        "distinct_replies_per_12": float(np.mean(distinct)),
        "replies_identical_to_words_only": float(same_as_words),
        "strong_experts": int(sum(sum(row) for row in atlas["counts"])),
        "strong_experts_shuffled": float(sum(sum(row) for row in atlas["null_counts"])),
    }
    moshi = args.root / "moshi" / "atlas_data.json"
    if moshi.exists():
        m = json.loads(moshi.read_text())["probe"]
        mb = int(np.argmax(m["by_voice"]))
        summary["moshi"] = {"probe_best_layer": mb - 1, "probe_held_out_voice": m["by_voice"][mb],
                            "probe_shuffled": m["floor"][mb], "probe_input_embeddings": m["by_voice"][0],
                            "decision_point_best": max(m["after_by_voice"])}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT / "out/emotions")
    parser.add_argument("--model", default="qwen3-omni")
    analyse(parser.parse_args())


if __name__ == "__main__":
    main()
