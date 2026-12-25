import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from judge_panel import EMOTIONS, OUT, auc, jensen_shannon, leaked_names, openrouter_key, openrouter_one
from judge_review_page import pick

PANEL = {"google/gemini-4-neon": {"reasoning": {"effort": "low"}, "max_tokens": 2000}, "qwen/qwen3.8-omni-flash": None, "xiaomi/mimo-v2.6-flash": None}
VERDICTS = OUT / "verdicts"
TOP_MASS = 0.15


def contested(total=60, per_dataset=14):
    return pick(json.loads((OUT / "scored.json").read_text()), total, per_dataset)


def slug(model):
    return model.replace("/", "_")


def collect(rows, budget, workers):
    if leaked_names(rows):
        raise SystemExit("refusing: clip names reveal labels")
    key = openrouter_key()
    spent = 0.0
    for model, options in PANEL.items():
        cache = VERDICTS / slug(model)
        cache.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(workers) as pool:
            for cost in pool.map(lambda r: openrouter_one(r, cache, key, model, options), rows):
                spent += cost
                if spent > budget:
                    raise SystemExit(f"stopped: spent ${spent:.4f}, over the ${budget} budget")
        print(model, "errors", len(list(cache.glob("*.error"))), f"spent so far ${spent:.4f}", flush=True)


def ratings_for(row):
    found = {}
    for model in PANEL:
        path = VERDICTS / slug(model) / f"{row['id']}.json"
        if path.exists():
            found[model] = json.loads(path.read_text())
    return found


def verdict(row, ratings):
    if not ratings:
        return None
    mixture = np.mean([r["mixture"] for r in ratings.values()], axis=0)
    order = [EMOTIONS[i] for i in np.argsort(-mixture) if mixture[i] >= TOP_MASS][:3] or [EMOTIONS[int(np.argmax(mixture))]]
    sarcasm = float(np.mean([r.get("sarcasm", 0) or 0 for r in ratings.values()]))
    candidates = {"emotion2vec": row["judges"]["emotion2vec"]["mixture"]}
    if "gemini" in row["judges"]:
        candidates["gemini"] = row["judges"]["gemini"]["mixture"]
    if row["reference"].get("mixture"):
        candidates["reference"] = row["reference"]["mixture"]
    distances = {name: float(jensen_shannon(mixture, m)) for name, m in candidates.items()}
    valence = float(np.mean([r.get("valence", 0) or 0 for r in ratings.values()]))
    arousal = float(np.mean([r.get("arousal", 0) or 0 for r in ratings.values()]))
    dimensional = row["judges"]["dimensional"]
    va_gaps = {"dimensional": abs(dimensional["valence"] - valence) + abs(dimensional["arousal"] - arousal)}
    if "gemini" in row["judges"]:
        va_gaps["gemini"] = abs(row["judges"]["gemini"]["valence"] - valence) + abs(row["judges"]["gemini"]["arousal"] - arousal)
    return {"id": row["id"], "dataset": row["dataset"], "emotions": order, "mixture": [round(float(v), 3) for v in mixture],
            "sarcastic": "yes" if sarcasm >= 0.5 else "no" if sarcasm <= 0.3 else "unsure", "sarcasm": round(sarcasm, 3),
            "closest": min(distances, key=distances.get), "distances": {k: round(v, 3) for k, v in distances.items()},
            "valence_arousal_gap": {k: round(v, 3) for k, v in va_gaps.items()},
            "panel_spread": round(float(np.mean([jensen_shannon(a["mixture"], b["mixture"]) for a, b in combinations(ratings.values(), 2)])), 3)
            if len(ratings) > 1 else None,
            "models": sorted(ratings)}


def summarise(rows, verdicts):
    done = [v for v in verdicts if v]
    by_id = {r["id"]: r for r in rows}
    wins = {}
    for v in done:
        wins[v["closest"]] = wins.get(v["closest"], 0) + 1
    names = sorted({k for v in done for k in v["distances"]})
    sarcasm_rows = [(v["sarcasm"], by_id[v["id"]]["judges"].get("gemini", {}).get("sarcasm"), by_id[v["id"]]["reference"].get("sarcasm"))
                    for v in done if by_id[v["id"]]["reference"].get("sarcasm") is not None]
    return {"clips": len(done), "closest_wins": wins,
            "mean_distance_to_panel": {n: round(float(np.mean([v["distances"][n] for v in done if n in v["distances"]])), 3) for n in names},
            "mean_valence_arousal_gap": {n: round(float(np.mean([v["valence_arousal_gap"][n] for v in done if n in v["valence_arousal_gap"]])), 3)
                                         for n in ("dimensional", "gemini")},
            "panel_spread_mean": round(float(np.mean(spreads)), 3) if (spreads := [v["panel_spread"] for v in done if v["panel_spread"] is not None]) else None,
            "models_per_clip": {str(n): sum(len(v["models"]) == n for v in done) for n in sorted({len(v["models"]) for v in done})},
            "sarcasm_auc": {"panel": auc([s for s, _, _ in sarcasm_rows], [l for _, _, l in sarcasm_rows]),
                            "gemini_3_8_flash": auc([g for _, g, _ in sarcasm_rows if g is not None], [l for _, g, l in sarcasm_rows if g is not None])},
            "by_dataset": {d: {n: sum(v["closest"] == n for v in done if v["dataset"] == d) for n in names} for d in sorted({v["dataset"] for v in done})}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["collect", "summarise"])
    parser.add_argument("--budget", type=float, default=0.8)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    rows = contested()
    if args.mode == "collect":
        collect(rows, args.budget, args.workers)
    verdicts = [verdict(r, ratings_for(r)) for r in rows]
    summary = summarise(rows, verdicts)
    (OUT / "verdicts.json").write_text(json.dumps({"summary": summary, "verdicts": [v for v in verdicts if v]}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
