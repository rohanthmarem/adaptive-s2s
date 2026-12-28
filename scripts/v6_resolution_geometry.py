import argparse
import json
from itertools import combinations, pairwise
from pathlib import Path

import numpy as np

from scripts import v6_resolution_score as prior

DESIGN = prior.OUTPUT.with_name("resolution_geometry_plan.json")
OUTPUT = prior.OUTPUT.with_name("resolution_geometry.json")
PLAN = json.loads(DESIGN.read_bytes())


def grid(rows):
    cells = {}
    for i, (person, line, label, _) in enumerate(rows):
        cells.setdefault((person, line, label), []).append(i)
    levels = {}
    for line in range(1, 20):
        cells_for_line = [
            [cells.get((person, line, label), []) for label in range(5)] for person in range(1, 7)
        ]
        if all(group for speaker in cells_for_line for group in speaker):
            levels[line] = cells_for_line
    if len(levels) < 10:
        raise ValueError("Insufficient balanced comparisons")
    return levels


def crossed(x, levels):
    return np.array(
        [
            [[x[indices].mean(axis=0) for indices in line[s]] for line in levels.values()]
            for s in range(6)
        ]
    )


def decompose(x):
    if x.ndim != 4 or not np.isfinite(x).all() or min(x.shape[:3]) < 2:
        raise ValueError("Invalid crossed measurements")
    axes = ("actor", "line", "emotion")
    centered = x.astype(np.float64) - x.mean(axis=(0, 1, 2), keepdims=True, dtype=np.float64)
    total = np.mean(centered**2)
    if total <= 0:
        raise ValueError("Constant measurements")
    results = {}
    components = {}
    for n in range(1, 4):
        for keep in combinations(range(3), n):
            other = tuple(i for i in range(3) if i not in keep)
            value = centered.mean(axis=other, keepdims=True)
            for earlier, term in components.items():
                if set(earlier) < set(keep):
                    value = value - term
            components[keep] = value
            key = "_".join(axes[k] for k in keep) if other else "residual"
            results[key] = float(np.mean(value**2) / total)
    if abs(sum(results.values()) - 1) > 1e-9:
        raise ValueError("Missing a variance component")
    return results


def center(probs):
    if (
        not np.isfinite(probs).all()
        or probs.min() < 0
        or probs.max() > 1
        or not np.allclose(probs.sum(axis=-1), 1, atol=1e-6, rtol=0)
    ):
        raise ValueError("Malformed posterior")
    logged = np.log(np.maximum(probs.astype(np.float64), 1e-9))
    return logged - logged.mean(axis=-1, keepdims=True)


def history(rows):
    params = PLAN["calibration"]
    rng = np.random.default_rng(params["seed"])
    size = params["history"]
    people = np.array([row[0] for row in rows])
    past = np.full((params["repeats"], len(rows), size), -1, dtype=np.int64)
    for draw in past:
        for actor in np.unique(people):
            seen = []
            for i in rng.permutation(np.flatnonzero(people == actor)):
                usable = [j for j in seen if rows[j][1] != rows[i][1]]
                if len(usable) >= size:
                    draw[i] = usable[-size:]
                seen.append(i)
    return past


def decisions(scores, indices):
    if scores.ndim != 3 or indices.ndim != 3 or scores.shape[1] != indices.shape[1]:
        raise ValueError("Reference and clips disagree")
    current = scores[:, None]
    memory = scores[:, indices.clip(min=0)]
    adjusted = current - memory.mean(axis=3)
    return {
        "raw": np.broadcast_to(current.argmax(axis=-1), adjusted.shape[:-1]),
        "reference": adjusted.argmax(axis=-1),
        "repeat": (current - memory[:, :, :, 0, :]).argmax(axis=-1),
    }


def rates(predictions, rows, indices):
    actors = np.array([row[0] for row in rows])
    true = np.array([row[2] for row in rows])
    valid = indices.min(axis=2) >= 0
    numbers = {}
    for name, pred in predictions.items():
        equal = (pred == true).mean(axis=0)
        outcome = []
        for speaker in np.unique(actors):
            mask = valid & (actors == speaker)
            if np.any(mask.sum(axis=1) == 0):
                raise ValueError("Missing actor in a trajectory")
            outcome.append(np.average(equal, axis=1, weights=mask).mean())
        numbers[name] = np.array(outcome)
    return numbers


def pooled(name, rows):
    with np.load(prior.bank.verified(name), allow_pickle=False) as reference:
        lengths = reference["lengths"]
        frames = reference["states"]
    if len(lengths) != len(rows):
        raise ValueError("Missing utterance")
    return reduce_ticks(frames, lengths)


def reduce_ticks(frames, lengths):
    if lengths.ndim != 1 or np.any(lengths < 1) or lengths.sum() != len(frames):
        raise ValueError("Invalid recording lengths")
    offsets = np.r_[0, np.cumsum(lengths)]
    return np.stack(
        [frames[start:end].mean(axis=0, dtype=np.float64) for start, end in pairwise(offsets)]
    )


def calculate():
    if prior.committed(DESIGN) != PLAN or prior.committed(prior.OUTPUT) != prior.score():
        raise ValueError("Changed prior measurement")
    rows = prior.speech.verified()
    levels = grid(rows)
    indices = history(rows)
    valid = (indices.min(axis=2) >= 0).sum(axis=1)
    sealed = prior.probe.sealed()
    if len(rows) != PLAN["denominator"] or set(PLAN["arms"]) != set(prior.bank.arms()):
        raise ValueError("Missing a prior control")
    draw = np.random.default_rng(860149).integers(0, 6, (10000, 6))
    result = {}
    for name in PLAN["arms"]:
        z = center(prior.read(name, sealed)["speaker"])
        if z.shape != (PLAN["seeds"], len(rows), 5):
            raise ValueError("Unexpected scores")
        components = [decompose(crossed(logits, levels)) for logits in z]
        stats = rates(decisions(z, indices), rows, indices)
        result[name] = {
            "features": decompose(crossed(pooled(name, rows), levels)),
            "logits": {k: float(np.mean([r[k] for r in components])) for k in components[0]},
            "accuracy": {k: float(v.mean()) for k, v in stats.items()},
            "reference_minus_raw": prior.compare(stats["reference"], stats["raw"], draw),
            "reference_minus_repeat": prior.compare(stats["reference"], stats["repeat"], draw),
        }
    return {
        "protocol": prior.digest(DESIGN),
        "parent": prior.digest(prior.OUTPUT),
        "source": prior.digest(Path(__file__)),
        "rows": len(rows),
        "complete_lines": list(levels),
        "balanced_cells": len(levels) * 30,
        "balanced_recordings": sum(
            len(group) for line in levels.values() for s in line for group in s
        ),
        "eligible_per_order": valid.tolist(),
        "arms": result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    report = calculate()
    if args.verify:
        if report != prior.committed(OUTPUT):
            raise ValueError("Changed diagnostic")
    else:
        prior.write_once(OUTPUT, report)
    print(report["balanced_cells"], report["arms"]["ordered"]["accuracy"])
