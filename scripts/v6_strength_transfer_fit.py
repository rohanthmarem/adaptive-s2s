from __future__ import annotations

import math

import numpy as np

from scripts import v6_perceived_strength_data as data
from scripts import v6_perceived_strength_features as light
from scripts import v6_strength_transfer_cache as cache


DESIGN = cache.registration()["design"]
BUNDLES = DESIGN["bundles"]
READERS = tuple(arm for arms in DESIGN["readers"].values() for arm in arms)
WIDTHS = {
    **{f"{arm}_{n}": n for n in DESIGN["widths"] for arm in BUNDLES},
    **{f"{name}_20": 20 for name in DESIGN["single_view_20"]},
    **{f"{arm}_{kind}": 8 for arm in READERS for kind in DESIGN["bottlenecks"]},
    "duration": 1, "gated_acted": 20, "gated_permuted": 20,
}
ARMS = (*WIDTHS, *light.ARMS, "gated_foreign")
TOTAL = sum(WIDTHS.values())


def combine(views, names, width):
    if not names or len(set(names)) != len(names) or not len(names) <= width <= cache.RANK:
        raise ValueError("Invalid budget or duplicated source")
    each, remainder = divmod(width, len(names))
    return np.concatenate([
        views[name][:, :each + (i >= len(names) - remainder)] for i, name in enumerate(names)
    ], axis=1)


def bottlenecks(logits):
    if logits.ndim != 2 or logits.shape[1] != 8 or not np.isfinite(logits).all():
        raise ValueError("Expected eight finite emotion logits")
    x = logits.astype(np.float64)
    weights = np.exp(x - x.max(axis=1, keepdims=True))
    return {
        "hard": np.eye(8)[x.argmax(axis=1)],
        "logits": x,
        "posterior": weights / weights.sum(axis=1, keepdims=True),
    }


def designs(views, logits, bank):
    if views.keys() != cache.WIDTHS.keys() or set(logits) != set(READERS):
        raise ValueError("Incomplete encoder coverage")
    n = len(bank["ordered"])
    if not n or any(x.shape != (n, cache.RANK) or not np.isfinite(x).all() for x in views.values()):
        raise ValueError("Invalid or unaligned projections")
    values = {
        f"{arm}_{width}": combine(views, names, width)
        for width in DESIGN["widths"] for arm, names in BUNDLES.items()
    }
    values.update({f"{name}_20": views[name][:, :20] for name in DESIGN["single_view_20"]})
    for arm in READERS:
        values.update({f"{arm}_{k}": v for k, v in bottlenecks(logits[arm]).items()})
    values["duration"] = bank["ordered"][:, :1]
    values["gated_acted"] = values["gated_permuted"] = values["gated_20"]
    if tuple(values) != tuple(WIDTHS) or any(v.shape != (n, WIDTHS[k]) for k, v in values.items()):
        raise ValueError("Arm count, dimensions or order changed")
    return values


def permuted(target):
    rng = np.random.Generator(np.random.PCG64(520059))
    return np.concatenate([rng.permutation(triple) for triple in target.reshape(-1, 3)])


def solve(x, target, replay=False):
    if (
        x.ndim != 2 or x.dtype.kind != "f" or not x.size or len(x) % 3
        or target.shape != (len(x),) or target.dtype != np.float64
        or not np.isfinite(x).all() or not np.isfinite(target).all()
    ):
        raise ValueError("Invalid pairwise design")
    width = x.shape[1]
    if replay:
        high, low = np.array([(i, j) for i in range(len(x)) for j in range(i - i % 3, i)]).T
        delta = x[high].astype(np.float64) - x[low]
        rms = np.maximum(np.linalg.norm(delta, axis=0) / math.sqrt(len(delta)), 1e-8)
        augmented = np.vstack((delta / rms, math.sqrt(10) * np.eye(width)))
        rhs = np.concatenate((target[high] - target[low], np.zeros(width)))
        coef = np.linalg.lstsq(augmented, rhs, rcond=None)[0]
        coef[np.all(delta == 0, axis=0)] = 0
        return coef / rms, None
    high, low = light.triplets(len(x)).T
    raw = x.astype(np.float64, copy=False)
    delta = raw[high] - raw[low]
    rms = np.maximum(np.sqrt(np.mean(delta**2, axis=0)), light.EPS)
    z = delta / rms
    gram = z.T @ z
    coef = np.linalg.solve(gram + 10 * np.eye(width), z.T @ (target[high] - target[low]))
    return coef / rms, int(np.linalg.matrix_rank(z))


def fit(values, target, replay=False):
    if (
        target.shape != (885,) or target.dtype != np.float64 or (target < 0).any() or (target > 100).any()
        or tuple(values) != tuple(WIDTHS)
    ):
        raise ValueError("Expected the fixed training design and original voice-only targets")
    controls = {
        "gated_acted": np.tile([20.0, 50.0, 80.0], 295),
        "gated_permuted": permuted(target),
    }
    coefficients, ranks = [], {}
    for arm, x in values.items():
        if x.shape != (885, WIDTHS[arm]):
            raise ValueError("Different training arm geometry")
        weights, ranks[arm] = solve(x, controls.get(arm, target), replay)
        coefficients.append(weights)
    return np.concatenate(coefficients), ranks


def predict(values, weights, bank, prosody, names):
    if (
        tuple(values) != tuple(WIDTHS) or weights.shape != (TOTAL,) or weights.dtype != np.float64
        or prosody.shape != (len(light.FITS), 20) or names != data.official_names(light.LEGACY)
        or len(bank["ordered"]) != len(names) or any(x.shape != (300, WIDTHS[k]) for k, x in values.items())
    ):
        raise ValueError("Invalid transfer inputs")
    scores = {}
    start = 0
    for arm, width in WIDTHS.items():
        scores[arm] = values[arm] @ weights[start:start + width]
        start += width
    for arm, coef in zip(light.FITS, prosody, strict=True):
        scores[arm] = bank[arm if arm in light.VIEWS else "ordered"] @ coef
    scores["shift"] = bank["shift"] @ prosody[0]
    scores["literal"] = np.array([int(name.split("-")[3]) for name in names])
    scores["first"] = np.tile([1, 0], 150)
    scores["second"] = 1 - scores["first"]
    for dest, source in (("foreign", "ordered"), ("gated_foreign", "gated_20")):
        scores[dest] = np.roll(scores[source].reshape(5, 60), -1, axis=0).ravel()
    result = np.column_stack([scores[k] for k in ARMS])
    if result.shape != (300, len(ARMS)) or result.dtype != np.float64 or not np.isfinite(result).all():
        raise ValueError("Incomplete predictions")
    return result


def reconstruct(values, weights, bank, prosody, names):
    pieces = np.split(weights, np.cumsum(list(WIDTHS.values()))[:-1])
    model = dict(zip(WIDTHS, pieces, strict=True))
    baseline = dict(zip(light.FITS, prosody, strict=True))
    donor = dict(zip(light.LEGACY, light.LEGACY[1:] + light.LEGACY[:1], strict=True))
    identities = [tuple(map(int, name[:-4].split("-"))) for name in names]
    lookup = {key: i for i, key in enumerate(identities)}
    if len(lookup) != 300 or names != data.official_names(light.LEGACY):
        raise ValueError("Different matched comparisons on replay")

    def scalar(x, w):
        return math.fsum((x * w).tolist())

    rows = []
    for i, key in enumerate(identities):
        level, take, speaker = key[3], key[5], key[6]
        other = lookup[(*key[:-1], donor[speaker])]
        scores = {arm: scalar(values[arm][i], coeff) for arm, coeff in model.items()}
        for arm, coeff in baseline.items():
            source = arm if arm in ("sorted", "shuffled") else "ordered"
            scores[arm] = scalar(bank[source][i], coeff)
        scores.update(
            shift=scalar(bank["shift"][i], baseline["ordered"]),
            foreign=scalar(bank["ordered"][other], baseline["ordered"]),
            gated_foreign=scalar(values["gated_20"][other], model["gated_20"]),
            literal=level, first=2 - take, second=take - 1,
        )
        rows.append([scores[arm] for arm in ARMS])
    return np.asarray(rows, dtype=np.float64)
