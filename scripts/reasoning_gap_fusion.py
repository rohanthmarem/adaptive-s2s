import json
from dataclasses import dataclass
from itertools import product
from math import fsum, log, log1p

from reasoning_gap_data import ACTIONS, CLOCK, require
from reasoning_gap_external_metric import CAP
from reasoning_gap_fusion_data import FOLDS, PLAN, TRANSFER
from reasoning_gap_trigger import FIRST

SPEC = json.loads(PLAN.read_bytes())
WAITS = tuple(SPEC["decision"]["waits_frames"])
SHORT = SPEC["decision"]["short_less_than_voiced_frames"]
PRICES = tuple(SPEC["fit"]["prices"])
PRIMARY = SPEC["fit"]["primary"]
FITS = (*SPEC["fit"]["ablations"], PRIMARY)
GUARDED = frozenset(SPEC["fit"]["guarded"])
SEARCH = SPEC["controls"]["smart_burst_search"]
RULES = tuple(
    product(*(SEARCH[k] for k in ("threshold", "fast", "slow", "short_slow")))
)
STATIC = ("smart_cap", "smart_burst_rule", "fast_veto", "gamma_cap")
TUNED = "smart_burst_search"
NEW = (*STATIC, TUNED, *FITS)
PRIOR = tuple(SPEC["controls"]["prior"])
ARMS = PRIOR + NEW
require(set(WAITS) <= set(ACTIONS) and WAITS[0] == FIRST, "Incompatible action grid")


def rule(name, x):
    short = x.count < SHORT
    if name == "smart_cap":
        return 7 if x.p >= 0.5 else 31
    if name == "smart_burst_rule":
        values = (11, 19, 35) if short else (7, 15, 27)
        return values[0 if x.p >= 0.85 else 1 if x.p >= 0.5 else 2]
    if name == "fast_veto":
        return 31 if short else 7 if x.p >= 0.9 else 19
    require(name == "gamma_cap", "Unknown static policy")
    return min(x.gamma19, 31)


def search_rule(params, x):
    threshold, fast, slow, short_slow = params
    if x.count < SHORT:
        return SEARCH["short_fast"] if x.p >= threshold else short_slow
    return fast if x.p >= threshold else slow


def bounds(name, x):
    if name not in GUARDED:
        return WAITS[0], WAITS[-1]
    if x.count < SHORT:
        return (15 if x.p >= 0.85 else 31), WAITS[-1]
    if x.p >= 0.85:
        return WAITS[0], 11
    return (19 if x.p < 0.35 else WAITS[0]), WAITS[-1]


def confidence(p):
    odds = log((p + 0.001) / (1.001 - p))
    return (p, odds, *(max(0, p - t) for t in (0.2, 0.5, 0.8)))


def features(name, x):
    require(name in FITS, "Unknown feature block")
    if name == "smart_fit":
        return confidence(x.p)
    short = int(x.count < SHORT)
    length = min(log1p(x.count), log1p(256))
    burst = (length, min(length, log1p(SHORT)), x.count / x.span, short)
    if name == "burst_fit":
        return burst
    gamma = (
        () if name == "smart_burst_fit" else (log(x.gamma18 / 19), log(x.gamma19 / 19))
    )
    if name == "gamma_burst_fit":
        return (*burst, *gamma, *(v * short for v in gamma))
    vector = (*burst, *confidence(x.p), *(v * x.p for v in burst))
    if name == "smart_burst_fit":
        return vector
    return (*vector, *gamma, *(v * short for v in gamma), *(v * x.p for v in gamma))


def targets(check, limit, ref):
    require(ref.end is not None, "Training expects complete general turns")
    gain, risk = [], []
    for wait in WAITS:
        time = check + (wait - FIRST) * CLOCK
        visible = wait <= limit and time <= ref.duration
        inside = visible and ref.end.start <= time < ref.end.stop + int(
            ref.end.stop == ref.duration
        )
        gain.append(max(0, 1 - (time - ref.end.start) / CAP) if inside else 0)
        risk.append(int(visible and time < ref.end.start))
    return gain + risk


def training_rows(data, refs, train):
    examples, rewards = [], []
    for key in train:
        row = data[key]
        for x, check, limit in zip(
            row.features, row.trace.shared, row.limits, strict=True
        ):
            if check <= row.duration:
                examples.append(x)
                rewards.append(targets(check, limit, refs[key]))
    require(examples, "Empty fit")
    return examples, rewards


def ridge(name, rows, y):
    import numpy as np

    x = np.asarray([features(name, event) for event in rows], dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-9] = 1.0
    z = (x - mean) / scale
    penalty = SPEC["fit"]["penalty"] * np.eye(z.shape[1])
    slopes = (
        np.linalg.solve(z.T @ z + penalty, z.T @ (y - y.mean(axis=0))) / scale[:, None]
    )
    intercept = y.mean(axis=0) - mean @ slopes
    require(np.isfinite(slopes).all() and np.isfinite(intercept).all(), "Nonfinite fit")
    return np.column_stack((intercept, slopes.T)).tolist()


def scores(name, weights, x):
    vector = (1.0, *features(name, x))
    return tuple(
        min(1.0, max(0.0, fsum(a * b for a, b in zip(w, vector, strict=True))))
        for w in weights
    )


def choose(name, x, output, price):
    low, high = bounds(name, x)
    n = len(WAITS)
    found = max(
        (output[i] - price * output[i + n], -wait)
        for i, wait in enumerate(WAITS)
        if low <= wait <= high
    )
    return -found[1]


def decide(model, x):
    if not model:
        return 19
    if "thresholds" in model:
        return search_rule(model["thresholds"], x)
    name = model["name"]
    return choose(name, x, scores(name, model["weights"], x), model["price"])


@dataclass(frozen=True, slots=True)
class Metric:
    early: int
    capped_us: int
    clean: int


def event_loss(ref, times):
    require(ref.end is not None, "Missing training end")
    early = bool(times) and times[0] < ref.end.start
    stop = ref.end.stop + int(ref.end.stop == ref.duration)
    delay = next(
        (t - ref.end.start for t in times if ref.end.start <= t < stop), CAP + 1
    )
    return Metric(int(early), min(CAP, delay), int(not early and delay <= CAP))


def totals(losses):
    values = list(losses)
    return Metric(
        sum(x.early for x in values),
        sum(x.capped_us for x in values),
        sum(x.clean for x in values),
    )


def select(losses, anchor):
    feasible = [
        (v.early, v.capped_us, -v.clean, j)
        for j, v in enumerate(losses)
        if v.capped_us <= anchor.capped_us and v.clean >= anchor.clean
    ]
    return min(feasible)[-1] if feasible else None


def partition(assignment, held):
    train = [k for k, v in assignment.items() if v[0] not in (held, TRANSFER)]
    test = [k for k, v in assignment.items() if v[0] == held]
    require(
        train
        and test
        and {assignment[k][1] for k in train}.isdisjoint(
            assignment[k][1] for k in test
        ),
        "Empty or connected train and evaluation",
    )
    return train, test


def inner(assignment, training):
    for fold in FOLDS:
        valid = [k for k in training if assignment[k][0] == fold]
        if valid:
            subset = [k for k in training if assignment[k][0] != fold]
            require(
                subset
                and {assignment[k][1] for k in subset}.isdisjoint(
                    assignment[k][1] for k in valid
                ),
                "Calibration group overlap",
            )
            yield subset, valid


def calibrated(data, refs, assignment, training):
    require(
        set(refs) == set(training)
        and all(assignment[k][2] == "general" for k in training),
        "Labels outside training fold",
    )
    anchor = totals(
        event_loss(refs[k], data[k].trace.releases["fixed_608"]) for k in training
    )
    rule_losses = [
        totals(
            event_loss(
                refs[k],
                data[k].schedule(search_rule(params, x) for x in data[k].features),
            )
            for k in training
        )
        for params in RULES
    ]
    optimum = select(rule_losses, anchor)
    models = {TUNED: None if optimum is None else {"thresholds": list(RULES[optimum])}}
    losses = {name: [[] for _ in PRICES] for name in FITS}
    used = []
    for subset, valid in inner(assignment, training):
        used.extend(valid)
        rows, y = training_rows(data, refs, subset)
        for name in FITS:
            weights = ridge(name, rows, y)
            for key in valid:
                row = data[key]
                outputs = [scores(name, weights, x) for x in row.features]
                for price, bucket in zip(PRICES, losses[name], strict=True):
                    waits = [
                        choose(name, x, out, price)
                        for x, out in zip(row.features, outputs, strict=True)
                    ]
                    bucket.append(event_loss(refs[key], row.schedule(waits)))
    require(sorted(used) == sorted(training), "Incomplete calibration coverage")
    rows, y = training_rows(data, refs, training)
    for name in FITS:
        best = select([totals(values) for values in losses[name]], anchor)
        models[name] = (
            None
            if best is None
            else {
                "name": name,
                "price": PRICES[best],
                "weights": ridge(name, rows, y),
            }
        )
    return models


def predict(row, models):
    result = {name: [rule(name, x) for x in row.features] for name in STATIC}
    for name in (TUNED, *FITS):
        result[name] = [decide(models[name], x) for x in row.features]
    return result
