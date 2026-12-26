import argparse
import json
import math
from collections import Counter
from pathlib import Path

from v6_focus_gate import estimate, predictions
from v6_focus_source import WORK, sha

from adaptive_s2s.focus_cue import peak

ARMS = ("gap", "max", "odds", "evidence", "single")


def features(codes):
    result = peak(codes)
    if result is None:
        return None
    index, diff = result
    if diff == 0:
        return index, dict.fromkeys(ARMS, 0)
    first, *rest = sorted((c for c in codes if c), reverse=True)
    odds = first / (256 - first)
    return index, {
        "gap": diff,
        "max": first,
        "odds": odds / (rest[0] / (256 - rest[0])),
        "evidence": odds / (1 + math.fsum(c / (256 - c) for c in rest)),
        "single": first / 256 * math.prod((256 - c) / 256 for c in rest),
    }


def annotate(rows):
    for speaker, codes, mask in rows:
        if len(mask) != len(codes):
            raise ValueError("Misaligned focus labels")
        top = features(codes)
        score = top[1] if top else dict.fromkeys(ARMS, 0)
        yield speaker, score, any(mask), bool(top and mask[top[0]])


def evaluate(rows, arm, cut):
    counts = Counter()
    for _, scores, requested, hit in rows:
        counts["requested" if requested else "unmarked"] += 1
        if scores[arm] > cut:
            counts["requested_calls" if requested else "baseline_fires"] += 1
            counts["correct_calls"] += int(hit)
    fields = ("requested", "unmarked", "baseline_fires", "requested_calls", "correct_calls")
    return {"cut": cut, **{k: counts[k] for k in fields}}


def calibrate(rows):
    n = sum(not marked for _, _, marked, _ in rows)
    idx = math.ceil(.95 * (n + 1)) - 1
    if not 0 <= idx < n:
        raise ValueError("Too few unmarked calibration clips")
    arms = {}
    for arm in ARMS:
        scores = sorted(s[arm] for _, s, marked, _ in rows if not marked)
        if arm == "gap":
            idx = max(idx, sum(s <= scores[idx] for s in scores) - 1)
        arms[arm] = evaluate(rows, arm, scores[idx])
    allowed = [a for a in ARMS if arms[a]["correct_calls"] >= .95 * arms[a]["requested_calls"]]
    chosen = max(allowed, key=lambda a: arms[a]["correct_calls"], default="gap")
    return {"arms": arms, "chosen": chosen}


def fit(rows):
    data = list(annotate(rows))
    return calibrate(data)


def run(output):
    original = json.loads((WORK / "gate.json").read_bytes())
    if estimate(WORK) != original:
        raise ValueError("The reference emphasis calibration changed")
    _, raw = predictions(WORK)
    rows = list(annotate(raw))
    frozen = calibrate(rows)
    base = frozen["arms"]["gap"]
    if base["cut"] != original["min_gap_exclusive"] or any(original[k] != v for k, v in base.items() if k != "cut"):
        raise ValueError("Changed calibration denominator")
    actors = {}
    for actor in sorted({row[0] for row in rows}):
        other = calibrate([row for row in rows if row[0] != actor])
        held = [row for row in rows if row[0] == actor]
        actors[actor] = {"chosen": other["chosen"], "arms": {
            arm: evaluate(held, arm, config["cut"]) for arm, config in other["arms"].items()
        }}
    _, raw = predictions(WORK, benchmark=True)
    unseen = list(annotate(raw))
    report = {"profile": sha(WORK / "gate.json"), "code": sha(Path(__file__)), "calibration": frozen,
              "speaker_sensitivity": actors, "unseen_text": {
                  k: evaluate(unseen, k, spec["cut"]) for k, spec in frozen["arms"].items()}}
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(frozen["chosen"])
    for label, arm in frozen["arms"].items():
        trial = report["unseen_text"][label]
        print(label, *(v[k] for v in (arm, trial) for k in ("baseline_fires", "correct_calls", "requested_calls")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args().out)
