import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FLOOR = 1e-6


def kl(base, other):
    tokens = sorted(set(base) | set(other))
    p = np.array([base.get(t, FLOOR) for t in tokens])
    q = np.array([other.get(t, FLOOR) for t in tokens])
    p, q = p / p.sum(), q / q.sum()
    return float((p * np.log(p / q)).sum())


def broken(reply):
    if reply is None:
        return False
    words = re.findall(r"\w+", reply.lower())
    if not words:
        return True
    run = longest = 1
    for a, b in zip(words, words[1:]):
        run = run + 1 if a == b else 1
        longest = max(longest, run)
    return longest >= 4


def summarise(rows):
    baseline = {r["clip"]: r for r in rows if r["kind"] == "baseline"}
    groups = defaultdict(list)
    for r in rows:
        if r["kind"] != "baseline" and r["clip"] in baseline:
            groups[(r["kind"], r["emotion"], r["layer"], r["strength"])].append(r)
    table = []
    for (kind, emotion, layer, strength), members in sorted(groups.items(), key=lambda kv: (kv[0][0], str(kv[0][1]), kv[0][2], kv[0][3])):
        base = [baseline[m["clip"]] for m in members]
        dist = [kl(dict(zip(b["top_ids"], b["top_probs"])), dict(zip(m["top_ids"], m["top_probs"]))) for b, m in zip(base, members)]
        row = {"kind": kind, "emotion": emotion, "layer": layer, "strength": strength, "n": len(members),
               "asked_changed": float(np.mean([m["asked"] != b["asked"] for b, m in zip(base, members)])),
               "probe_changed": float(np.mean([m["probe"] != b["probe"] for b, m in zip(base, members)])),
               "first_word_kl": float(np.mean(dist)),
               "asked_answers": dict(sorted(((a, sum(m["asked"] == a for m in members)) for a in {m["asked"] for m in members}), key=lambda kv: -kv[1]))}
        if emotion:
            row["asked_is_target"] = float(np.mean([m["asked"] == emotion for m in members]))
            row["asked_is_target_at_baseline"] = float(np.mean([b["asked"] == emotion for b in base]))
            row["probe_is_target"] = float(np.mean([m["probe"] == emotion for m in members]))
            row["probe_is_target_at_baseline"] = float(np.mean([b["probe"] == emotion for b in base]))
        if members[0].get("reply") is not None:
            row["reply_changed"] = float(np.mean([m["reply"] != b["reply"] for b, m in zip(base, members)]))
            row["reply_broken"] = float(np.mean([broken(m["reply"]) for m in members]))
        table.append(row)
    return {"baseline_clips": len(baseline),
            "baseline_asked": dict(sorted(((a, sum(b["asked"] == a for b in baseline.values())) for a in {b["asked"] for b in baseline.values()}), key=lambda kv: -kv[1])),
            "conditions": table}


def analyse(args):
    rows = [json.loads(line) for line in (args.root / "steer" / "results.jsonl").read_text().splitlines() if line.strip()]
    summary = summarise(rows)
    (args.root / "steer" / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"baseline answers when asked: {summary['baseline_asked']}")
    print(f"{'kind':7s} {'emotion':7s} {'layer':>5s} {'str':>4s} {'asked→target':>13s} {'probe→target':>13s} {'asked Δ':>8s} {'reply Δ':>8s} {'KL':>6s} {'broken':>7s}")
    for r in summary["conditions"]:
        target = f"{r.get('asked_is_target', float('nan')):.2f} ({r.get('asked_is_target_at_baseline', float('nan')):.2f})"
        probe = f"{r.get('probe_is_target', float('nan')):.2f} ({r.get('probe_is_target_at_baseline', float('nan')):.2f})"
        print(f"{r['kind']:7s} {str(r['emotion']):7s} {r['layer']:>5} {r['strength']:>4} {target:>13s} {probe:>13s} "
              f"{r['asked_changed']:>8.2f} {r.get('reply_changed', float('nan')):>8.2f} {r['first_word_kl']:>6.2f} {r.get('reply_broken', float('nan')):>7.2f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT / "out/emotions/qwen3-omni")
    analyse(parser.parse_args())


if __name__ == "__main__":
    main()
