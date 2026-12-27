from __future__ import annotations

import fcntl
import json
import os
import resource
import signal
import time
from collections import defaultdict
from statistics import mean

from reasoning_floor_data import CACHE, EXPERIMENT, FEEDBACK, digest, save
from reasoning_floor_guard import preflight, pressure, swap, usage
from reasoning_floor_labels import ACTIONS

PLAN = EXPERIMENT / "reasoning_floor_audit_plan.json"
OUTPUT = EXPERIMENT / "reasoning_floor_audit.json"
PLAN_HASH = "2384b2c7b78e068e4b2dd5c4cf727f35215abd6a2c4b074d366b74f4e114de31"


def change(values, groups):
    by_team = defaultdict(list)
    for group, gain in zip(groups, values, strict=True):
        by_team[group].append(float(gain))
    effects = [mean(bucket) for bucket in by_team.values()]
    wins = sum(v > 1e-9 for v in effects)
    losses = sum(v < -1e-9 for v in effects)
    if len(effects) < 2:
        raise ValueError("Too few teams")
    loo = [(sum(effects) - v) / (len(effects) - 1) for v in effects]
    return {
        "teams_win_tie_loss": [wins, len(effects) - wins - losses, losses],
        "mean": round(mean(effects), 7),
        "leave_one_out": [round(min(loo), 7), round(max(loo), 7)],
        "pooled_sum": round(sum(map(float, values)), 7),
    }


def matches(records, y, ids):
    buckets = defaultdict(lambda: [[], []])
    for i in ids:
        if y[i] not in (0, 2):
            continue
        r = records[i]
        key = (r["speaker"], r["word"], r["ticks"], r["overlap"])
        buckets[key][int(y[i] == 2)].append((r["id"], i))
    return [
        (a[1], b[1])
        for left, right in buckets.values()
        for a, b in zip(sorted(left), sorted(right), strict=False)
    ]


def metrics(p, y, meta, pairs, top20):
    import numpy as np

    predicted = p.argmax(1)
    best = p.max(1)
    routed = (predicted != 3) & (best >= 0.75)
    correct = predicted == y
    value = np.where(routed, 4 * correct.astype(int) - 3, 0)
    log_true = np.log(p[np.arange(len(y)), y].astype(float).clip(min=1e-12))
    by_class = {}
    for k, name in enumerate(ACTIONS):
        rows = y == k
        by_class[name] = [
            int(rows.sum()),
            int((rows & correct).sum()),
            int((rows & correct & routed).sum()),
        ]
    features = {
        "role_correct": correct.astype(int),
        "log_likelihood": log_true,
        "utility": value,
    }
    if top20:
        labels = p[:, :3].argmax(1)
        conf = p[:, :3].max(1)
        good = np.zeros(len(y), dtype=int)
        for group in set(meta["team"]):
            ids = np.flatnonzero(meta["team"] == group)
            ranked = sorted(ids, key=lambda i: (-float(conf[i]), meta["id"][i]))
            chosen = ranked[: len(ids) // 5]
            good[chosen] = labels[chosen] == y[chosen]
        features["top20_correct"] = good
    if pairs:
        left, right = np.array(pairs, dtype=int).T
        signs = np.log(np.maximum(p[:, 0], 1e-12)) - np.log(np.maximum(p[:, 2], 1e-12))
        features["ordered"] = (signs[left] - signs[right] > 1e-6).astype(int)
        features["both_correct"] = (correct[left] & correct[right]).astype(int)
    return features, by_class


def audit(name, mask, meta, y, arms, plan, reported):
    ref = reported["panels"][name]
    if ref["n"] != int(mask.sum()):
        raise ValueError("Different subgroup")
    local = meta[mask]
    truth = y[mask]
    target = name == "feedback"
    pairs = matches(local, truth, range(len(local))) if "donor" not in name else []
    team = local["team"]
    team_pairs = [team[a] for a, _ in pairs]
    values = {}
    classes = {}
    for arm, p in arms.items():
        if arm == "shuffled" and "donor" not in name:
            continue
        observed = ref["arms"][arm]
        data, labels = metrics(p[mask], truth, local, pairs, target)
        expected = observed["right"] - 3 * observed["wrong"]
        if expected != data["utility"].sum():
            raise ValueError("Mismatched selected actions")
        if target and (
            data["top20_correct"].sum() != observed["top20"]["right"]
            or round(float(data["role_correct"].mean()), 6) != observed["accuracy"]
        ):
            raise ValueError("Accuracy or fixed budget changed")
        if pairs:
            tally = reported["matched_pairs"][name]
            alignment = tally["arms"][arm]
            if (
                len(pairs) != tally["pairs"]
                or alignment["rank_correct"] != data["ordered"].sum()
                or alignment["both_argmax_correct"] != data["both_correct"].sum()
            ):
                raise ValueError("Changed pair membership or counts")
        values[arm] = data
        classes[arm] = labels
    contrasts = {}
    for a, b in plan["contrasts"]:
        if b not in values:
            continue
        contrasts[a + "_minus_" + b] = {
            metric: change(
                v - values[b][metric],
                team_pairs if metric in ("ordered", "both_correct") else team,
            )
            for metric, v in values[a].items()
        }
    if target:
        diff = values["fused"]["utility"] - values["context"]["utility"]
        for group, expected in reported["primary"]["by_team_per100"].items():
            if round(float(diff[team == group].mean() * 100), 6) != expected:
                raise ValueError("Primary effect changed")
    return {
        "n": len(truth),
        "pairs": len(pairs),
        "retention": classes,
        "effects": contrasts,
    }


def aggregate():
    import numpy as np
    from benchmark_reasoning_floor import LOCK, SCORES
    from reasoning_floor_score import RESULTS, join

    if digest(PLAN) != PLAN_HASH:
        raise ValueError("Audit plan changed")
    plan = json.loads(PLAN.read_text())
    for path, key in ((SCORES, "predictions"), (RESULTS, "results"), (LOCK, "lock")):
        if digest(path) != plan[key + "_sha256"]:
            raise ValueError("Different calculation or prediction freeze")
    reported = json.loads(RESULTS.read_text())
    locked = json.loads(LOCK.read_text())
    with np.load(SCORES, allow_pickle=False) as source:
        meta, p, flipped, swap = [
            source[k] for k in ("meta", "probabilities", "shuffled", "source")
        ]
    y = join(meta)["y"]
    if np.bincount(y, minlength=4).tolist() != reported["panels"]["all"]["role_counts"]:
        raise ValueError("Incomplete reference classes")
    mapping = locked["arms"]
    arms = {
        k: p[:, mapping.index(k)] for k in plan["arms"] if not k.startswith("shuffled")
    }
    arms["shuffled"] = flipped
    feedback = np.isin(meta["word"], sorted(FEEDBACK))
    clean = ~meta["overlap"]
    changed = swap != np.arange(len(meta))
    populations = {
        "feedback": feedback,
        "feedback_no_overlap": feedback & clean,
        "feedback_changed_donor": feedback & changed,
        "feedback_changed_donor_no_overlap": feedback & clean & changed,
    }
    if list(populations) != plan["panels"]:
        raise ValueError("Incomplete set of panels")
    result = {
        "plan_sha256": PLAN_HASH,
        "post_readout_only": True,
        "per_team_deltas": "positive_favors_first_arm",
        "retention_columns": [
            "members",
            "argmax_correct",
            "correctly_routed_at_frozen_threshold",
        ],
        "panels": {
            name: audit(name, mask, meta, y, arms, plan, reported)
            for name, mask in populations.items()
        },
    }
    save(OUTPUT, result)
    print(result["panels"]["feedback"]["effects"]["fused_minus_context"])


def guarded():
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    from guard_spoken_reasoning import environment

    os.environ.update(environment() | {"CUDA_VISIBLE_DEVICES": ""})
    with (CACHE / "job.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old, before = preflight(6, 480)
        time.sleep(5)
        low, after = preflight(6, 480)
        if before["swapouts"] != after["swapouts"] or low > old:
            raise SystemExit("Swap changed during preflight")
        peak = 0
        level = 0
        start = time.monotonic()

        def check(*_):
            nonlocal low, peak, level
            state = usage(os.getpid())
            peak = max(
                peak,
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                state.peak_physical_bytes,
                state.resident_bytes,
                state.physical_bytes,
            )
            level = max(level, pressure())
            used, free = swap()
            if (
                used > low
                or free < 480
                or level > 2
                or peak >= 90 * 2**20
                or time.monotonic() - start > 25
            ):
                raise SystemExit("Metadata guard reached")
            low = min(low, used)

        signal.signal(signal.SIGALRM, check)
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.02, 0.02)
            aggregate()
            check()
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            print(
                {
                    "seconds": round(time.monotonic() - start, 4),
                    "peak_mib": peak / 2**20,
                    "pressure": level,
                    "initial": after,
                }
            )


if __name__ == "__main__":
    guarded()
