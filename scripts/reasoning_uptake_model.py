from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import pairwise
from time import perf_counter_ns

import numpy as np
from reasoning_uptake_data import SCENES
from scipy.optimize import minimize
from scipy.special import expit

WH = frozenset(["what", "when", "why", "where", "who", "whose", "which", "how", "whom"])
AUX = frozenset(
    [
        "is",
        "are",
        "am",
        "were",
        "was",
        "have",
        "has",
        "had",
        "will",
        "would",
        "should",
        "must",
        "might",
        "do",
        "does",
        "did",
        "could",
        "can",
        "shall",
    ]
)
OPINION = frozenset(
    [
        "like",
        "think",
        "feel",
        "prefer",
        "agree",
        "suggest",
        "want",
        "seem",
        "reckon",
        "good",
        "better",
        "best",
        "okay",
        "fine",
        "right",
    ]
)
FILLER = frozenset(
    ["um", "uh", "er", "ah", "well", "hmm", "mm", "so", "and", "but", "or"]
)
SPECS = {
    "words": ("surface",),
    "direct": ("surface", "past", "duration"),
    "semantic": ("surface", "past", "duration"),
    "cheap": ("surface", "past", "duration", "level"),
    "lag": ("surface", "past", "duration", "level", "previous"),
    "current": ("surface", "past", "duration", "level", "contour"),
    "no_aux": ("surface", "past", "duration", "level", "contour"),
}


@dataclass(slots=True)
class Sample:
    key: str
    team: str
    speaker: str
    literal: str
    width: int
    us: int
    surface: set[str]
    past: set[str]
    duration: tuple
    level: tuple
    contour: tuple
    previous: tuple | None


def terms(words):
    return tuple(re.sub("[^a-z0-9']", "", w.text) or "_" for w in words)


def surface(tokens):
    first = next((w for w in tokens if w not in FILLER), tokens[0])
    present = set(tokens)
    features = {"w:" + t for t in present}
    features.update("b:" + a + " " + b for a, b in pairwise(tokens))
    features.update("head" + str(i) + ":" + w for i, w in enumerate(tokens[:3]))
    features.update("tail" + str(i) + ":" + w for i, w in enumerate(tokens[::-1][:2]))
    features.add("first:" + first)
    for name, on in (
        ("wh_initial", first in WH),
        ("aux", first in AUX),
        ("wh", bool(present & WH)),
        ("stance", bool(present & OPINION)),
        ("second_person", "you" in present),
        ("modal", bool(present & {"could", "should", "would", "shall"})),
        ("confirm", tokens[-1] in {"right", "okay", "yeah", "ok", "huh"}),
        ("choice", "or" in present),
        ("hesitant", bool(present & {"um", "uh", "er"})),
        ("negation", "not" in present or any(w.endswith("n't") for w in present)),
    ):
        if on:
            features.add("form:" + name)
    return features


def prefix(q, events, words):
    start = q.first.start
    past = [
        e
        for e in events
        if e.text and start - 12_000_000 <= e.start < start and e.end <= start
    ]
    past.sort(key=lambda w: (w.end, w.start, w.key))
    before = terms(past)
    context = {
        ("self:" if e.channel == q.last.channel else "other:") + w
        for e, w in zip(past, before, strict=True)
    }
    context.update("recent:" + t for t in before[-6:])
    common = set(words) & set(before)
    context.update("echo:" + w for w in common)
    gaps = [max(b.start - a.end, 0) for a, b in pairwise(q.words)]
    length = q.last.end - start
    timing = (
        math.log(len(words)),
        math.log(length),
        math.log1p(q.last.end - q.last.start),
        math.log1p(q.first.end - q.first.start),
        len(words) * 1e6 / length,
        sum(gaps) / length,
        max(gaps, default=0) / length,
        sum(w in FILLER for w in words),
        len(common) / len(set(words)),
        len(past),
        len({w.channel for w in past}),
        sum(w.channel == q.last.channel for w in past),
        sum(a.channel != b.channel for a, b in pairwise(past)),
        int(bool(past) and past[-1].channel == q.last.channel),
        math.log1p(start - past[-1].end if past else 12_000_000),
    )
    return context, timing


def acoustic(frames, q):
    first, stop = q.frame_range
    if not 0 <= first < stop <= len(frames):
        raise ValueError("Invalid pre-end acoustic range")
    x = frames[first:stop, 32:].astype(np.float64)
    if x.shape[1] != 10 or not np.isfinite(x).all() or np.max(np.abs(x)) > 4.001:
        raise ValueError("Corrupt terminal frames")
    voiced = x[:, 4] > 0
    level = (x[:, 0].mean(), voiced.mean())
    pitch = x[voiced, 2]
    count = max(1, len(pitch) // 3)
    cues = (
        [
            pitch.mean(),
            pitch.std(),
            pitch[-count:].mean() - pitch[:count].mean(),
            x[voiced, 3].mean(),
            x[voiced, 3][-count:].mean(),
        ]
        if len(pitch)
        else [0.0] * 5
    )
    n = max(1, len(x) // 3)
    cues.extend(
        [
            x[:, 0].std(),
            x[-n:, 0].mean() - x[:n, 0].mean(),
            voiced[-n:].mean() - voiced[:n].mean(),
        ]
    )
    for index in (5, 6, 7, 9):
        v = x[:, index]
        cues.extend([v.mean(), v.std(), v[-n:].mean() - v[:n].mean()])
    return level, tuple(cues)


def samples(row, source):
    frames = np.load(
        SCENES / "causal" / (row["meeting"] + ".npy"), mmap_mode="r", allow_pickle=False
    )
    if frames.shape != (row["ticks"] * 4, 42) or frames.dtype != np.float16:
        raise ValueError("Unexpected AMI feature cache")
    history = defaultdict(list)
    for q in source.questions:
        speaker = row["speakers"][q.last.channel]
        words = terms(q.words)
        context, duration = prefix(q, source.events, words)
        level, cues = acoustic(frames, q)
        previous = next(
            (c for t, c in reversed(history[speaker]) if t <= q.first.start), None
        )
        history[speaker].append((q.last.end, cues))
        yield Sample(
            sha256(q.last.key.encode()).hexdigest(),
            row["team"],
            speaker,
            " ".join(words),
            len(words),
            q.last.end - q.first.start,
            surface(words),
            context,
            duration,
            level,
            cues,
            previous,
        )


def features(items, n_fit):
    counts = Counter()
    for x in items[:n_fit]:
        counts.update(x.surface | x.past)
    order = sorted(
        (k for k, n in counts.items() if n >= 2), key=lambda k: (-counts[k], k)
    )[:1200]
    blocks = {}
    scales = {}
    for name in ("surface", "past"):
        vocabulary = sorted(
            set(order) & set().union(*(getattr(i, name) for i in items[:n_fit]))
        )
        where = {k: j for j, k in enumerate(vocabulary)}
        block = np.zeros((len(items), len(where)))
        for i, x in enumerate(items):
            for k in getattr(x, name):
                if k in where:
                    block[i, where[k]] = 1
        blocks[name] = block
        scales[name] = vocabulary
    for name in ("duration", "level", "contour"):
        block = np.asarray([getattr(x, name) for x in items], dtype=float)
        mean = block[:n_fit].mean(0)
        std = np.maximum(block[:n_fit].std(0), 1e-6)
        blocks[name] = np.clip((block - mean) / std, -4, 4)
        scales[name] = [mean.tolist(), std.tolist()]
    mean, std = np.asarray(scales["contour"])
    lag = np.asarray([x.previous if x.previous is not None else mean for x in items])
    blocks["previous"] = np.clip((lag - mean) / std, -4, 4)
    return blocks, scales


def shuffles(items, seed):
    rng = np.random.default_rng(seed)
    speakers = defaultdict(list)
    for i, x in enumerate(items):
        speakers[x.speaker].append(i)
    table = np.tile(np.arange(len(items)), (64, 1))
    for ids in speakers.values():
        ids.sort(key=lambda i: (items[i].width, items[i].us, items[i].key))
        for group in np.array_split(ids, math.ceil(len(ids) / 4)):
            n = len(group)
            if n > 1:
                rotations = rng.integers(1, n, size=(64, 1))
                table[:, group] = group[(np.arange(n) + rotations) % n]
    return table


def targets(replies, head, auxiliary):
    active = np.asarray([r.route >= 0 for r in replies])
    if head == 0:
        return active.astype(float), np.ones(len(active))
    extra = np.asarray([r.source in (5, 11) for r in replies]) * (
        0.5 if auxiliary else 0.0
    )
    total = active + extra
    successes = np.asarray([r.route == 1 for r in replies]) + extra * np.asarray(
        [r.source == 11 for r in replies]
    )
    return successes / np.maximum(total, 0.5), total


def logistic(x, y, mass, c):
    if min(mass @ y, mass @ (1 - y)) <= 0:
        raise ValueError("Both response classes required in training")

    def loss(w):
        z = x @ w[:-1] + w[-1]
        r = mass * (expit(z) - y)
        value = mass @ (np.logaddexp(0, z) - y * z) + 0.5 * (w[:-1] @ w[:-1]) / c
        grad = np.empty_like(w)
        grad[:-1] = x.T @ r + w[:-1] / c
        grad[-1] = r.sum()
        return value, grad

    fit = minimize(
        loss,
        np.zeros(x.shape[1] + 1),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 400, "ftol": 1e-10},
    )
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError(f"Fit failed {fit.message}")
    return fit.x


def predict(x, coef):
    return expit(x @ coef[:-1] + coef[-1])


def choose(blocks, fit, dev, teams, penalties):
    n = len(fit)
    x = np.hstack([blocks[k][: n + len(dev)] for k in SPECS["semantic"]])
    trace = []
    selected = []
    for h in (0, 1):
        scored = []
        target = targets(fit, h, True)
        gold, mask = targets(dev, h, False)
        for c in penalties:
            coef = logistic(x[:n], *target, c)
            error = (predict(x[n:], coef) - gold) ** 2
            means = [
                error[(teams == t) & (mask > 0)].mean()
                for t in np.unique(teams[mask > 0])
            ]
            if not means:
                raise ValueError("No development support")
            scored.append([float(np.mean(means)), c])
        selected.append(min(scored)[1])
        trace.append(scored)
    return selected, trace


def confidence(probs):
    gate, route = probs[..., 0], probs[..., 1]
    return gate * np.maximum(route, 1 - route)


def timing(x, w):
    runs = []
    for i in range(542):
        row = x[i % len(x)]
        start = perf_counter_ns()
        predict(row, w)
        elapsed = perf_counter_ns() - start
        if i >= 30:
            runs.append(elapsed / 1000)
    return {
        "n": len(runs),
        "p50_us": float(np.median(runs)),
        "p95_us": float(np.percentile(runs, 95)),
    }


def train(items, fit, dev, settings):
    n = len(fit)
    m = n + len(dev)
    blocks, scales = features(items, n)
    teams = np.array([item.team for item in items[n:m]])
    selected, trace = choose(blocks, fit, dev, teams, settings["inverse_penalties"])
    prior = np.array(
        [
            np.average(y, weights=mass)
            for y, mass in (targets(fit, h, False) for h in (0, 1))
        ]
    )
    raw = {"prior": np.tile(prior, (len(items) - n, 1))}
    models = {}
    latency = {}
    for name, columns in SPECS.items():
        x = np.hstack([blocks[k] for k in columns])
        auxiliary = name not in ("direct", "words", "no_aux")
        w = np.column_stack(
            [logistic(x[:n], *targets(fit, h, auxiliary), selected[h]) for h in (0, 1)]
        )
        raw[name] = predict(x[n:], w)
        models[name] = w
        latency[name] = timing(x[m:], w)
        del x
    thresholds = {
        k: float(np.quantile(confidence(v[: len(dev)]), 0.8)) for k, v in raw.items()
    }
    thresholds["shuffle"] = thresholds["current"]
    predictions = {k: v[len(dev) :] for k, v in raw.items()}
    donors = shuffles(items[m:], settings["shuffle_seed"])
    extra = blocks["contour"][m:]
    w = models["current"]
    boundary = w.shape[0] - 1 - extra.shape[1]
    fixed = np.hstack([blocks[k][m:] for k in SPECS["cheap"]]) @ w[:boundary] + w[-1]
    extra_score = extra @ w[boundary:-1]
    if not np.allclose(
        expit(fixed + extra_score), predictions["current"], atol=1e-10, rtol=0
    ):
        raise ValueError("Inconsistent contour partition")
    predictions["shuffle"] = expit(fixed[None] + extra_score[donors])
    meta = {
        "penalty_grid_Brier_and_C": trace,
        "selected_C_gate_and_route": selected,
        "thresholds": thresholds,
        "features": {k: v.shape[1] for k, v in blocks.items()},
        "lag_present": sum(x.previous is not None for x in items[m:]),
        "shuffled_count": int(np.sum(donors[0] != np.arange(len(donors[0])))),
    }
    return predictions, models, scales, donors, meta, latency
