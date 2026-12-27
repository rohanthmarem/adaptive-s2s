from __future__ import annotations

import numpy as np
from reasoning_floor_data import FEEDBACK

from .reasoning_floor_time_data import BINS
from .reasoning_floor_time_policy import (
    HORIZON_MS,
    PRICE,
    PRICES,
    ROUTABLE,
    SCHEDULE,
    STEP_MS,
    Decisions,
    Tree,
    route,
)

FIXED = tuple(f"{kind}{ms}" for kind in ("direct", "tree") for ms in SCHEDULE) + (
    "abstain",
)
ADAPTIVE = ("onset", "exact", "preserve_top", "binary_exact", "confidence", *PRICES)


def static_bits(scores, first, task):
    table = scores[task + "_bit"]
    n = ROUTABLE[task]
    rows = np.arange(len(table))
    if not np.array_equal(table[:, 0, 0], table[:, 0, 1]):
        raise ValueError("Immediate logits used observed activity")
    for j, ms in enumerate(SCHEDULE):
        p = table[rows, j, (first < j).astype(np.int8)]
        yield (
            f"direct{ms}",
            Decisions(
                route(p, n), np.full(len(table), ms), p.argmax(-1), p[:, :n].max(1)
            ),
        )


def decisions(scores, first, task):
    tree = Tree(scores["onset"], scores[task], task)
    output = dict(static_bits(scores, first, task))
    fixed = {"tree" + str(ms): tree.decide(first, ms) for ms in SCHEDULE}
    output.update(fixed)
    output["abstain"] = Decisions(
        np.full(len(first), tree.n),
        np.zeros(len(first), int),
        np.full(len(first), -1),
        np.zeros(len(first)),
    )
    for mode in ADAPTIVE:
        if mode == "binary_exact":
            both = scores[task + "_bit"][:, -1]
            branches = both[:, (np.arange(BINS + 1) < BINS).astype(int)]
            output[mode] = Tree(scores["onset"], branches, task).decide(first, "exact")
        else:
            output[mode] = tree.decide(first, mode)
    for mode in ("exact", "onset", "binary_exact", "preserve_top"):
        target = output["direct160" if mode == "binary_exact" else "tree160"]
        if not np.array_equal(output[mode].action, target.action):
            raise ValueError("Lossless route did not reproduce terminal action")
    if not np.array_equal(output["preserve_top"].top, output["tree160"].top):
        raise ValueError("Terminal label changed")
    return output


def values(y, result, task):
    sent = result.action != ROUTABLE[task]
    return np.where(sent, np.where(y == result.action, 1, -3), 0)


def group_mean(groups, data):
    return float(np.mean([data[groups == g].mean() for g in np.unique(groups)]))


def feedback(meta):
    return np.isin(meta["word"], sorted(FEEDBACK))


def select_control(scores, meta, truth, task):
    keep = feedback(meta)
    groups = meta["team"][keep]
    y = truth[task][keep]
    results = decisions(scores[keep], meta["onset"][keep], task)
    candidates = {}
    for name in FIXED:
        choice = results[name]
        reward = values(y, choice, task)
        candidates[name] = group_mean(
            groups, reward - PRICE * choice.delay / HORIZON_MS
        )
    selected = min(
        FIXED, key=lambda name: (-candidates[name], results[name].delay[0], name)
    )
    return {
        "selected": selected,
        "net_per100": {k: round(v * 100, 6) for k, v in candidates.items()},
    }


def streamed(tree, first, mode):
    checked = tree.decide(first, mode)
    for plan, event, action, elapsed in zip(
        tree.compile(mode), first, checked.action, checked.delay, strict=True
    ):
        listener = plan.start()
        while listener.action is None:
            listener.advance(bool(listener.elapsed_ms // STEP_MS == event))
        if (listener.action, listener.elapsed_ms) != (action, elapsed):
            raise ValueError("Incremental and offline replay differ")
    return len(first)
