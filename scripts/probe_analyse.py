import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from judge_panel import EMOTIONS
from personaplex_probe import DELIVERIES, FRAME, RATE, SPECIAL, active_loudness

PROBE = ROOT / "out/personaplex/probe"
MIN_SPEECH_S = 0.5
TRACKED = ("valence", "arousal", "sad", "angry", "happy")


def load_runs(folder):
    progress = folder / "runs.jsonl"
    if progress.exists():
        return [json.loads(line) for line in progress.read_text().splitlines()]
    return json.loads((folder / "results.json").read_text())


def run_key(row):
    return f"{row['context_id']}-s{row['seed']}-{row['delivery']}"


def response_audio(row, agent):
    return agent[row["events"][-1]["start_frame"] * FRAME:]


def response_text(row):
    return "".join(p for p in row["pieces"][row["events"][-1]["start_frame"]:] if p not in SPECIAL.values()).strip()


def score(folder):
    import librosa
    import soundfile as sf
    from judge_panel import dimensional_scorer, emotion2vec_scorer

    cache_path = folder / "judges.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    rows = [r for r in load_runs(folder) if run_key(r) not in cache]
    if not rows:
        return
    emotion2vec, dimensional = emotion2vec_scorer(), dimensional_scorer()
    for index, row in enumerate(rows, 1):
        stereo, _ = sf.read(folder / row["wav"], dtype="float32")
        audio = response_audio(row, stereo[:, 0])
        entry = active_loudness(audio)
        if entry["speech_s"] >= MIN_SPEECH_S:
            audio16 = librosa.resample(audio, orig_sr=RATE, target_sr=16000)
            judged = emotion2vec(audio16, embedding=True)
            entry.update(mixture=judged["mixture"], embedding=judged["embedding"], **dimensional(audio16))
        cache[run_key(row)] = entry
        if index % 50 == 0:
            cache_path.write_text(json.dumps(cache))
            print(folder.name, index, len(rows), flush=True)
    cache_path.write_text(json.dumps(cache))


def tracked_values(judge):
    if "mixture" not in judge:
        return None
    mixture = dict(zip(EMOTIONS, judge["mixture"]))
    return {"valence": judge["valence"], "arousal": judge["arousal"], **{e: mixture[e] for e in ("sad", "angry", "happy")}}


def judge_features(judge):
    spoke = "mixture" in judge
    mixture = judge["mixture"] if spoke else [0.0] * len(EMOTIONS)
    dims = [judge[k] for k in ("valence", "arousal", "dominance")] if spoke else [0.0] * 3
    return [*mixture, *dims, judge["speech_s"], (judge["active_db"] or -90.0) / 90.0, float(spoke)]


def embedding_features(judge, width):
    return [*(judge.get("embedding") or [0.0] * width), float("mixture" in judge)]


def decode(features, labels, groups, model="linear"):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    labels, groups = np.asarray(labels), np.asarray(groups)
    hits = []
    for group in np.unique(groups):
        test = groups == group
        if model == "text":
            pipeline = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2), LogisticRegression(C=1.0, max_iter=2000))
            train_x, test_x = [f for f, t in zip(features, test) if not t], [f for f, t in zip(features, test) if t]
        else:
            pipeline = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=4000))
            train_x, test_x = np.asarray(features)[~test], np.asarray(features)[test]
        if len(set(labels[~test])) < 2:
            continue
        pipeline.fit(train_x, labels[~test])
        hits.extend(pipeline.predict(test_x) == labels[test])
    return float(np.mean(hits))


def shuffle_within(labels, blocks, rng):
    labels, blocks = np.asarray(labels).copy(), np.asarray(blocks)
    for block in np.unique(blocks):
        where = np.flatnonzero(blocks == block)
        labels[where] = labels[rng.permutation(where)]
    return labels


def decodability(features, labels, groups, blocks, model="linear", permutations=100, seed=0):
    observed = decode(features, labels, groups, model)
    rng = np.random.default_rng(seed)
    null = [decode(features, shuffle_within(labels, blocks, rng), groups, model) for _ in range(permutations)]
    return {"accuracy": round(observed, 3), "chance": round(1 / len(set(labels)), 3), "null_mean": round(float(np.mean(null)), 3),
            "null_95": round(float(np.quantile(null, 0.95)), 3), "p": round((1 + sum(n >= observed for n in null)) / (1 + permutations), 4)}


def paired_deltas(rows, judges, boot=2000, seed=0):
    by_key = {(r["context_id"], r["seed"], r["delivery"]): tracked_values(judges[run_key(r)]) for r in rows}
    contexts = sorted({r["context_id"] for r in rows})
    seeds = sorted({r["seed"] for r in rows})
    rng = np.random.default_rng(seed)
    report = {}
    for delivery in [d for d in DELIVERIES if d != "neutral"]:
        per_context = []
        for context in contexts:
            pairs = [(by_key.get((context, s, delivery)), by_key.get((context, s, "neutral"))) for s in seeds]
            deltas = [[d[m] - n[m] for m in TRACKED] for d, n in pairs if d and n]
            if deltas:
                per_context.append(np.mean(deltas, axis=0))
        if not per_context:
            continue
        per_context = np.asarray(per_context)
        draws = per_context[rng.integers(0, len(per_context), (boot, len(per_context)))].mean(axis=1)
        low, high = np.quantile(draws, [0.025, 0.975], axis=0)
        report[delivery] = {m: {"mean": round(float(per_context[:, i].mean()), 3), "ci95": [round(float(low[i]), 3), round(float(high[i]), 3)],
                                "abs_mean": round(float(np.abs(per_context[:, i]).mean()), 3)} for i, m in enumerate(TRACKED)}
        report[delivery]["contexts"] = len(per_context)
    floor = []
    for context in contexts:
        neutral = [by_key.get((context, s, "neutral")) for s in seeds]
        neutral = [n for n in neutral if n]
        floor += [[abs(a[m] - b[m]) for m in TRACKED] for i, a in enumerate(neutral) for b in neutral[i + 1:]]
    report["seed_noise_floor_abs"] = {m: round(float(np.mean([f[i] for f in floor])), 3) for i, m in enumerate(TRACKED)} if floor else None
    return report


def behaviour(rows):
    table = {}
    for delivery in DELIVERIES:
        subset = [r for r in rows if r["delivery"] == delivery]
        if not subset:
            continue
        latencies = [r["latency_s"] for r in subset if r["latency_s"] is not None]
        table[delivery] = {"runs": len(subset), "replied": round(float(np.mean([r["replied"] for r in subset])), 3),
                           "talks_during_target": round(float(np.mean([bool(r["during_target"]) for r in subset])), 3),
                           "median_latency_s": float(np.median(latencies)) if latencies else None,
                           "mean_speech_s": round(float(np.mean([r["speech_s"] for r in subset])), 2)}
    return table


def analyse_folder(folder, permutations):
    rows = load_runs(folder)
    judges = json.loads((folder / "judges.json").read_text())
    rows = [r for r in rows if run_key(r) in judges]
    labels = [r["delivery"] for r in rows]
    groups = [r["context_id"] for r in rows]
    blocks = [f"{r['context_id']}-{r['seed']}" for r in rows]
    width = next((len(j["embedding"]) for j in judges.values() if j.get("embedding")), 0)
    return {"runs": len(rows), "contexts": len(set(groups)),
            "decodability": {
                "judges": decodability([judge_features(judges[run_key(r)]) for r in rows], labels, groups, blocks, permutations=permutations),
                "emotion2vec_embedding": decodability([embedding_features(judges[run_key(r)], width) for r in rows], labels, groups, blocks,
                                                      permutations=max(20, permutations // 5)),
                "text": decodability([response_text(r) for r in rows], labels, groups, blocks, model="text", permutations=permutations)},
            "paired_deltas": paired_deltas(rows, judges), "behaviour": behaviour(rows)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["score", "analyse"])
    parser.add_argument("--folders", default="step2-default,step2-empathetic,step2-mirror")
    parser.add_argument("--permutations", type=int, default=200)
    parser.add_argument("--out", default="step2-analysis.json")
    args = parser.parse_args()
    folders = [PROBE / name for name in args.folders.split(",")]
    if args.mode == "score":
        for folder in folders:
            score(folder)
        return
    report = {folder.name: analyse_folder(folder, args.permutations) for folder in folders}
    (PROBE / args.out).write_text(json.dumps(report, indent=1))
    print(json.dumps({name: {"decodability": r["decodability"], "behaviour": r["behaviour"]} for name, r in report.items()}, indent=1))


if __name__ == "__main__":
    main()
