import argparse
from itertools import combinations, product
from pathlib import Path

import numpy as np

from scripts import run_v6_resolution as job
from scripts import v6_language_score as metrics
from scripts import v6_resolution_aesdd as speech
from scripts import v6_resolution_bank as bank
from scripts import v6_resolution_probe as probe
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

OUTPUT = job.PLAN.with_name("resolution_test.json")


def same_line(rows):
    candidates = {}
    for i, (speaker, line, label, take) in enumerate(rows):
        if line == 20:
            continue
        candidates.setdefault((speaker, line), []).append(i)
    pairs = [
        (i, j)
        for group in candidates.values()
        for i, j in combinations(group, 2)
        if rows[i][2] != rows[j][2]
    ]
    if not pairs:
        raise ValueError("No matched readings")
    l, r = zip(*pairs, strict=True)
    return np.array(l), np.array(r)


def summarize(rows, probs):
    target = np.array([r[2] for r in rows])
    actors = np.array([r[0] for r in rows])
    groups = np.unique(actors)
    if (
        probs.ndim != 3
        or not len(probs)
        or probs.shape[1:] != (len(rows), 5)
        or not np.isfinite(probs).all()
        or not np.allclose(probs.sum(-1), 1, rtol=0, atol=1e-6)
        or probs.min() < 0
        or probs.max() > 1
        or set(target) != set(range(5))
    ):
        raise ValueError("Invalid Greek predictions")
    left, right = same_line(rows)
    probs = probs.astype(np.float64)
    a, b = target[left], target[right]
    hit = probs.argmax(-1) == target
    paired = hit[:, left] & hit[:, right]
    assigned = probs[:, left, a] * probs[:, right, b]
    swapped = probs[:, left, b] * probs[:, right, a]
    decision = (assigned > swapped) + 0.5 * (assigned == swapped)
    if not np.array_equal(np.unique(actors[left]), groups):
        raise ValueError("Missing actor in paired task")
    values = np.array([hit[:, actors == g].mean() for g in groups])
    per_seed = [metrics.stats(target, pred, actors) for pred in probs.argmax(-1)]
    means = {k: float(np.mean([v[k] for v in per_seed])) for k in ("WA", "UA", "WF1")}
    means["actor_macro_WA"] = float(values.mean())
    means["per_seed"] = per_seed
    means["same_words"] = {
        "pairs": len(left),
        "both_correct": float(np.mean([paired[:, actors[left] == g].mean() for g in groups])),
        "assignment": float(np.mean([decision[:, actors[left] == g].mean() for g in groups])),
    }
    return means, values


def compare(a, b, weights):
    if (
        a.ndim != 1
        or not 3 <= len(a) <= 10
        or a.shape != b.shape
        or not np.isfinite([a, b]).all()
        or weights.ndim != 2
        or weights.shape[1] != len(a)
        or weights.dtype.kind not in "iu"
        or weights.min() < 0
        or weights.max() >= len(a)
    ):
        raise ValueError("Inconsistent speaker pairing")
    difference = (a - b) * 100
    signs = np.array(list(product((-1, 1), repeat=len(a))))
    p = np.mean(np.abs(signs @ difference) >= abs(difference.sum()) - 1e-10)
    interval = probe.recipe()["bootstrap"]["quantiles"]
    return {
        "delta_pp": float(difference.mean()),
        "interval_pp": np.quantile(difference[weights].mean(1), interval).tolist(),
        "p": float(p),
        "actors_won": int((difference > 0).sum()),
        "actors_tied": int((difference == 0).sum()),
        "actors_lost": int((difference < 0).sum()),
    }


def passes(rows):
    checks = probe.recipe()["primary"]
    return (
        all(
            rows[r["versus"]]["delta_pp"] >= r["min_pp"] and rows[r["versus"]]["interval_pp"][0] > 0
            for r in checks["all"]
        )
        and rows["wide"]["p"] <= checks["sign_p_vs_wide_lte"]
    )


def read(arm, receipt):
    series = {"speaker": [], "clip": []}
    for path, _, info in probe.tasks(arm):
        entry = receipt["items"][str(path.relative_to(speech.ROOT))]
        if entry != [digest(path), digest(path.with_suffix(".json"))]:
            raise ValueError("Changed prediction material")
        with np.load(path, allow_pickle=False) as data:
            series[info["mode"]].append(data["probs"][np.argsort(data["held"])])
    return {mode: np.stack(part) for mode, part in series.items()}


def score():
    protocol = probe.recipe()
    receipt = probe.sealed()
    rows = speech.verified()
    n = len({r[0] for r in rows})
    plan = protocol["bootstrap"]
    draw = np.random.default_rng(plan["seed"]).integers(0, n, size=(plan["n"], n))
    results = {}
    macro = {}
    parity = {}
    for arm in bank.arms():
        if arm in protocol["models"]:
            with np.load(bank.verified(arm), allow_pickle=False) as f:
                clips, ticks, error = f["parity"]
                if clips != len(rows) or ticks != f["lengths"].sum() or not 0 <= error <= 0.00015:
                    raise ValueError("Invalid causal replay")
                parity[arm] = {"clips": int(clips), "ticks": int(ticks), "max_abs": float(error)}
        for track, p in read(arm, receipt).items():
            result, x = summarize(rows, p)
            results.setdefault(track, {"arms": {}})["arms"][arm] = result
            macro.setdefault(track, {})[arm] = x
    focus = protocol["primary"]["arm"]
    for track, data in results.items():
        values = macro[track]
        data["comparisons"] = {
            name: compare(values[focus], v, draw) for name, v in values.items() if name != focus
        }
    primary = results[protocol["primary"]["track"]]["comparisons"]
    return {
        "predictions": digest(probe.PRED),
        "protocol": digest(job.PLAN),
        "scorer": digest(Path(__file__)),
        "actors": n,
        "rows": len(rows),
        "train_or_validation_pcm_overlap": receipt["duplicates_in_fit_or_validation"],
        "parity": parity,
        "reference": protocol["reference"],
        **results,
        "passed": bool(passes(primary)),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--verify", action="store_true")
    summary = score()
    if cli.parse_args().verify:
        if committed(OUTPUT) != summary:
            raise ValueError("Greek comparison changed")
    else:
        write_once(OUTPUT, summary)
    print(
        summary["rows"],
        summary["actors"],
        summary["speaker"]["comparisons"]["wide"],
        summary["passed"],
    )
