from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Schedule:
    draws: np.ndarray
    weight: np.ndarray
    counts: dict
    distinct: dict


def pin(row):
    return hashlib.sha256(np.asarray(row, dtype="<i8").tobytes()).hexdigest()


def allocation(counts, n):
    if (
        not counts
        or type(n) is not int
        or n <= 0
        or any(type(x) is not int or x < 1 for x in counts.values())
    ):
        raise ValueError("Positive integer domain sizes required")
    total = sum(counts.values())
    if n > total:
        raise ValueError("Replacement forbidden")
    used = {k: n * v // total for k, v in counts.items()}
    by_remainder = sorted(counts, key=lambda k: (-(n * counts[k] % total), k))
    for k in by_remainder[: n - sum(used.values())]:
        used[k] += 1
    if min(used.values()) < 1:
        raise ValueError("Unrepresented corpus")
    return used


def sources_by_code(source):
    if (
        source.ndim != 1
        or source.dtype.kind not in "iu"
        or set(np.unique(source)) != {0, 6, 7, 8, 9, 10}
    ):
        raise ValueError("Unexpected source inventory")
    return {code: np.flatnonzero(source == code) for code in range(6, 11)}


def schedule(config, source, seed):
    groups = sources_by_code(source)
    base = config["base"]
    length = config["epoch"]
    epochs = base["epochs"]
    if (
        seed not in base["seeds"]
        or config["maximum_steps"] != math.ceil(length / base["batch_size"]) * epochs
    ):
        raise ValueError("Unexpected seed or update count")
    old = {k: len(groups[k]) for k in (6, 7, 8)}
    if (
        len(source) - sum(map(len, groups.values())) != config["development_count"]
        or sum(old.values()) != length
    ):
        raise ValueError("Changed prior development or training split")
    counts = allocation(old, config["old"]["draw"])
    counts.update({9: config["new"]["subesco"], 10: config["new"]["mcae"]})
    if sum(counts.values()) != length or any(
        not config["minimum_per_epoch"] <= n <= len(groups[k]) for k, n in counts.items()
    ):
        raise ValueError("Infeasible per-epoch budget")
    weight = np.zeros(len(source), dtype=np.float32)
    for k, indices in groups.items():
        weight[indices] = length / (len(groups) * counts[k])
    draws = []
    for epoch in range(1, epochs + 1):
        subsets = []
        for k, indices in groups.items():
            rng = np.random.default_rng([seed, epoch, config["external_epoch_salt"], k])
            subsets.append(rng.permutation(indices)[: counts[k]])
        joint = np.random.default_rng([seed, epoch, config["joint_salt"]])
        draws.append(joint.permutation(np.concatenate(subsets)))
    sampled = np.stack(draws)
    unique = np.unique(sampled)
    distinct = {k: int((source[unique] == k).sum()) for k in groups}
    if any(
        distinct[k] < len(groups[k]) * config["min_complete_coverage_per_source"] for k in groups
    ):
        raise ValueError("Insufficient unique rows")
    return Schedule(sampled, weight, counts, distinct)


def strata(keys):
    grouped = defaultdict(list)
    for i, k in enumerate(keys):
        if k is not None:
            grouped[k].append(i)
    if not grouped or any(len(g) < 2 for g in grouped.values()):
        raise ValueError("No legal rotation")
    return grouped.values()


def check_cycles(keys, index):
    n = len(keys)
    if (
        index.shape != (n,)
        or index.dtype.kind not in "iu"
        or not np.array_equal(np.sort(index), np.arange(n))
    ):
        raise ValueError("Expected a complete permutation")
    for i, k in enumerate(keys):
        if (k is None and i != index[i]) or keys[index[i]] != k:
            raise ValueError("Control crossed a stratum")
    for group in strata(keys):
        current = group[0]
        for j in range(len(group)):
            current = index[current]
            if current == group[0] and j + 1 != len(group):
                raise ValueError("Expected one complete cycle")


def rotation(keys, config, seed):
    if seed not in config["base"]["seeds"]:
        raise ValueError("Unregistered seed")
    index = np.arange(len(keys))
    rng = np.random.default_rng([seed, config["rotation_salt"]])
    for group in strata(keys):
        ordered = rng.permutation(group)
        index[ordered] = np.roll(ordered, -1)
    check_cycles(keys, index)
    return index
