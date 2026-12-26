from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from benchmark_policy_check import eligible, evaluate, load_experiment, paired_ap
from benchmark_policy_planner import decisions, ranking
from policy_check_data import DEST, digest
from scipy.stats import rankdata
from train_policy_check import ARTIFACT

RESULTS = Path("experiments/policy/check_pairs.json")
MAX_GAP = 500


def all_pairs(ev, draws=2000):
    buckets = defaultdict(list)
    for i, row in enumerate(ev.rows):
        buckets[row["speaker"], row["text"]].append(i)
    rows = []
    rng = np.random.default_rng(42)
    y, z = ev.y, ev.fused
    for (_, text), ids in buckets.items():
        a = np.asarray(ids)
        marked, plain = a[y[a] == 1], a[y[a] == 0]
        if not len(marked) or not len(plain):
            continue
        teams = {ev.rows[i]["team"] for i in a}
        if len(teams) != 1 or np.ptp(ev.words[a]) != 0:
            raise ValueError("Unmatched speaker group or wording")
        n = len(marked)
        count = n * len(plain)
        offset = n * (n + 1) / 2
        ranks = rankdata(z[a])
        observed = (ranks[y[a] == 1].sum() - offset) / count
        permutations = rng.permuted(np.broadcast_to(ranks, (draws, len(a))), axis=1)
        simulated = (permutations[:, :n].sum(axis=1) - offset) / count
        pos, neg = z[marked] >= ev.threshold, z[plain] >= ev.threshold
        rows.append(
            {
                "team": teams.pop(),
                "wording": text,
                "comparisons": count,
                "units": len(ids),
                "observed": float(observed),
                "shuffled": simulated,
                "right_only": int(pos.sum() * (~neg).sum()),
                "wrong_only": int(neg.sum() * (~pos).sum()),
            }
        )
    if not rows:
        return {"strata": 0}
    groups, inverse = np.unique([r["team"] for r in rows], return_inverse=True)
    wordings = np.array([r["wording"] for r in rows])
    values = np.array([r["observed"] for r in rows])
    shuffled = np.mean([r["shuffled"] for r in rows], axis=0)
    means = []
    if len(groups) > 1:
        counts = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=draws)
        means = np.average(np.broadcast_to(values, (draws, len(values))), weights=counts[:, inverse], axis=1)
    phrases = np.unique(wordings)
    return {
        "units": sum(r["units"] for r in rows),
        "comparisons": sum(r["comparisons"] for r in rows),
        "strata": len(rows),
        "phrases": len(phrases),
        "groups": len(groups),
        "text_rank_accuracy": 0.5,
        "stratum_mean": float(values.mean()),
        "comparison_mean": float(np.average(values, weights=[r["comparisons"] for r in rows])),
        "phrase_mean": float(np.mean([values[wordings == p].mean() for p in phrases])),
        "min_leave_one_phrase_out": (
            float(min(values[wordings != p].mean() for p in phrases)) if len(phrases) > 1 else None
        ),
        "min_leave_one_group_out": (
            float(min(values[inverse != i].mean() for i in range(len(groups)))) if len(groups) > 1 else None
        ),
        "stratum_mean_group_bootstrap_ci95": np.quantile(means, [0.025, 0.975]).tolist()
        if len(means)
        else None,
        "draws": draws,
        "within_stratum_shuffle": {
            "mean": float(shuffled.mean()),
            "interval95": np.quantile(shuffled, [0.025, 0.975]).tolist(),
            "match_or_exceed_aligned": int((shuffled >= values.mean()).sum()),
        },
        "right_only": sum(r["right_only"] for r in rows),
        "wrong_only": sum(r["wrong_only"] for r in rows),
    }


def adjacent(ev):
    previous = {}
    pairs = []
    for i in sorted(range(len(ev.rows)), key=lambda j: (ev.rows[j]["meeting"], ev.rows[j]["start"])):
        row = ev.rows[i]
        if not row["voice"]:
            continue
        key = row["meeting"], row["speaker"], len(row["text"].split())
        if key in previous:
            j = previous[key]
            if 0 <= row["start"] - ev.rows[j]["end"] <= MAX_GAP:
                pairs.append((i, j))
        previous[key] = i
    if not pairs:
        return {"n": 0}
    current, earlier = np.asarray(pairs).T
    y = ev.y[current]
    text = ev.words[current]
    aligned = text + ev.voice[current]
    lagged = text + ev.voice[earlier]
    return {
        "n": len(y),
        "positive": int(y.sum()),
        "within_seconds": MAX_GAP * 0.02,
        "text": ranking(y, text),
        "earlier": ranking(y, lagged) | decisions(y, lagged >= ev.threshold),
        "aligned": ranking(y, aligned) | decisions(y, aligned >= ev.threshold),
        "aligned_vs_earlier": paired_ap([ev.rows[i] for i in current], y, lagged, aligned)
        if y.any()
        else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEST)
    parser.add_argument("--model", type=Path, default=ARTIFACT)
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()
    result = {"policy_sha256": digest(args.model)}
    for split in ("validation", "other", "test"):
        planner, budget, rows, _, meta = load_experiment(args.data, args.model, split)
        ev = evaluate([r for r in rows if eligible(r)], planner, budget)
        result[split] = {
            "input_sha256": meta["sha256"],
            "same_speaker_same_words": all_pairs(ev),
            "same_speaker_same_word_count_recent": adjacent(ev),
        }
        print(split, result[split])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
