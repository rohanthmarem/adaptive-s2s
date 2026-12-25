import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

OUT = ROOT / "out/trelis/entrainment"
MAX_GAP, MIN_OVERLAP = 2.0, -1.0
MIN_SECONDS, MIN_WORDS, MIN_PER_SPEAKER = 1.0, 3, 4
LAG = 4
PERMUTATIONS = 1000


def utterance_pairs(rows, min_gap=MIN_OVERLAP):
    pairs = []
    for _, row in rows.iterrows():
        utterances = row["utterances"]
        if utterances is None or len({u["speaker"] for u in utterances}) < 2:
            continue
        clean = []
        for u in utterances:
            seconds = float(u["end_s"]) - float(u["start_s"])
            words = len(str(u["text"]).split())
            emotion = u.get("emotion") or {}
            clean.append({"speaker": u["speaker"], "start": float(u["start_s"]), "end": float(u["end_s"]),
                          "rate": words / seconds if seconds >= MIN_SECONDS and words >= MIN_WORDS else None,
                          "tag": emotion.get("tag") if emotion.get("status") == "ok" else None})
        rates = defaultdict(list)
        for u in clean:
            if u["rate"] is not None:
                rates[u["speaker"]].append(u["rate"])
        stats = {s: (np.mean(v), np.std(v) + 1e-6) for s, v in rates.items() if len(v) >= MIN_PER_SPEAKER}
        for u in clean:
            u["z"] = (u["rate"] - stats[u["speaker"]][0]) / stats[u["speaker"]][1] if u["rate"] is not None and u["speaker"] in stats else None
        for index, (first, second) in enumerate(zip(clean, clean[1:])):
            gap = second["start"] - first["end"]
            if first["speaker"] == second["speaker"] or not min_gap <= gap <= MAX_GAP:
                continue
            earlier = next((clean[j] for j in range(index - 1, -1, -1)
                            if clean[j]["speaker"] == first["speaker"] and index - j >= LAG), None)
            pairs.append({"recording": row["recording_id"], "a": first, "b": second, "a_lagged": earlier})
    return pairs


def correlation(x, y):
    return float(np.corrcoef(x, y)[0, 1])


def within_recording_permutation(values, recordings, rng):
    shuffled = values.copy()
    for recording in np.unique(recordings):
        index = np.flatnonzero(recordings == recording)
        shuffled[index] = values[rng.permutation(index)]
    return shuffled


def rate_test(pairs, rng):
    usable = [p for p in pairs if p["a"]["z"] is not None and p["b"]["z"] is not None]
    a = np.array([p["a"]["z"] for p in usable])
    b = np.array([p["b"]["z"] for p in usable])
    recordings = np.array([p["recording"] for p in usable])
    observed = correlation(a, b)
    null = np.array([correlation(a, within_recording_permutation(b, recordings, rng)) for _ in range(PERMUTATIONS)])
    lagged = [p for p in usable if p["a_lagged"] is not None and p["a_lagged"]["z"] is not None]
    lag_r = correlation(np.array([p["a_lagged"]["z"] for p in lagged]), np.array([p["b"]["z"] for p in lagged]))
    adjacent_same = correlation(np.array([p["a"]["z"] for p in lagged]), np.array([p["b"]["z"] for p in lagged]))
    return {"pairs": len(usable), "recordings": int(len(np.unique(recordings))), "r_adjacent": observed,
            "null_mean": float(null.mean()), "null_95": float(np.percentile(null, 95)), "p": float((null >= observed).mean()),
            "lag_pairs": len(lagged), "r_adjacent_on_lag_pairs": adjacent_same, f"r_lag_{LAG}": lag_r}


def tag_test(pairs, rng):
    usable = [p for p in pairs if p["a"]["tag"] and p["b"]["tag"]]
    a = np.array([p["a"]["tag"] for p in usable])
    b = np.array([p["b"]["tag"] for p in usable])
    recordings = np.array([p["recording"] for p in usable])
    observed = float((a == b).mean())
    null = np.array([(a == within_recording_permutation(b, recordings, rng)).mean() for _ in range(PERMUTATIONS)])
    lagged = [p for p in usable if p["a_lagged"] is not None and p["a_lagged"]["tag"]]
    per_tag = {}
    for tag in sorted(set(a)):
        follows = b[a == tag]
        others = b[a != tag]
        if len(follows) >= 20:
            per_tag[tag] = {"n": int(len(follows)), "p_next_same": float((follows == tag).mean()), "p_next_same_otherwise": float((others == tag).mean())}
    return {"pairs": len(usable), "agreement": observed, "null_mean": float(null.mean()), "null_95": float(np.percentile(null, 95)),
            "p": float((null >= observed).mean()), "lag_pairs": len(lagged),
            "agreement_adjacent_on_lag_pairs": float(np.mean([p["a"]["tag"] == p["b"]["tag"] for p in lagged])),
            f"agreement_lag_{LAG}": float(np.mean([p["a_lagged"]["tag"] == p["b"]["tag"] for p in lagged])),
            "per_tag": per_tag, "tag_counts": {t: int((b == t).sum()) for t in sorted(set(b))}}


def run(args):
    from trelis_bursts import load_rows

    rows = load_rows()
    pairs = utterance_pairs(rows, args.min_gap)
    rng = np.random.default_rng(0)
    report = {"min_gap_s": args.min_gap, "speaking_rate": rate_test(pairs, rng), "emotion_tag": tag_test(pairs, rng),
              "notes": "rate is words per second per utterance, z-scored within speaker and recording; tags are the dataset's machine emotion labels; null shuffles the second speaker's turns within each recording; lag pairs the second turn with the first speaker's turn at least 4 utterances earlier"}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / ("summary.json" if args.min_gap == MIN_OVERLAP else f"summary_gap{args.min_gap:g}.json")).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-gap", type=float, default=MIN_OVERLAP)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
