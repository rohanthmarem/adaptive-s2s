import numpy as np

from scripts.speech_eq_data import PLAN


def positions(n):
    return np.stack(
        [
            np.random.default_rng(seed).integers(0, 2, (n, 2), dtype=np.int8)
            for seed in PLAN["evaluation"]["seeds"]
        ]
    )


def prefer(scores, first):
    return np.where(
        scores[..., 1] == scores[..., 0], first, scores[..., 1] > scores[..., 0]
    ).astype(np.int8)


def gestures(user, initial, previous):
    target = np.empty_like(previous)
    target[..., 0] = 0.5 * previous[..., 0] + 0.5 * np.maximum(0, user[..., 0]) + 0.45
    target[..., 1] = (
        0.5 * previous[..., 1]
        + 0.5 * user[..., 1]
        - 0.25
        + 0.25 * (user[..., 1] - initial[..., 1])
    )
    target[..., 2] = 0.75 * previous[..., 2] + 0.25 * user[..., 2] - 0.15
    return target


def distance(pair, target):
    return (
        np.abs(pair - target[..., None, :]) * PLAN["policy"]["context"]["weights"]
    ).sum(axis=-1)


def choose(attr, label, first):
    if label == "second":
        return 1 - first
    n = len(attr)
    rows = np.arange(n)
    selected = []
    for step, (latest, at) in enumerate(((2, 3), (5, 6))):
        context = rows
        if label == "borrowed":
            shift = PLAN["controls"]["matched_shift"] * (step + 1)
            context = (rows + shift) % n
            if np.any(context == rows):
                raise ValueError("Cannot permute contexts")
        user = attr[context, latest]
        initial = attr[context, 0]
        previous = attr[context, 1] if not step else attr[rows, 3 + selected[0]]
        pair = attr[:, at : at + 2]
        if label == "steady":
            score = -distance(pair, previous)
        elif label == "rapport":
            score = -distance(pair, user)
        elif label == "warm_calm":
            score = pair[..., 0] - pair[..., 1]
        elif label == "warm":
            score = pair[..., 0]
        elif label == "calm":
            score = -pair[..., 1]
        elif label in ("situated", "borrowed", "reversed"):
            miss = distance(pair, gestures(user, initial, previous))
            score = miss if label == "reversed" else -miss
        else:
            raise ValueError("Unrecognized policy")
        selected.append(prefer(score, first[..., step]))
    return np.stack(selected, axis=-1)


def attributes(attr):
    if attr.ndim != 3 or attr.shape[1:] != (8, 3) or not np.isfinite(attr).all():
        raise ValueError("Expected eight valence, activation, dominance vectors")
    first = positions(len(attr))
    return {
        name: choose(attr.astype(float, copy=False), name, first)
        for name in PLAN["policies"]
    }


def active_index(stats):
    if (
        stats.ndim != 3
        or stats.shape[1:] != (8, 4)
        or not np.isfinite(stats).all()
        or (stats[..., 0] <= 0).any()
        or (stats[..., 2] < 0).any()
        or (stats[..., 3] <= 0).any()
    ):
        raise ValueError("Bad acoustic measurements")
    scale = PLAN["policy"]["active_index"]
    return (
        stats[..., 1] / scale["energy_dbfs"]
        + stats[..., 2] / scale["voiced_pitch_sd_st"]
        - np.log(stats[..., 0]) / scale["negative_log_seconds"]
    )


def probes(stats):
    active = active_index(stats)
    first = positions(len(stats))
    result = {"slot_first": first}
    alternatives = active[:, [[3, 4], [6, 7]]]
    user = active[:, [2, 5], None]
    result["mirror"] = prefer(-np.abs(alternatives - user), first)
    result["less_active"] = prefer(-alternatives, first)
    for i, name in enumerate(
        ("longer", "louder", "higher_pitch_spread", "longer_encoding")
    ):
        result[name] = prefer(stats[:, [[3, 4], [6, 7]], i], first)
    return result
