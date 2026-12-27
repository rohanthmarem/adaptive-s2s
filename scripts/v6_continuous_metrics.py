import numpy as np


def spans(values):
    mask = np.asarray(values, dtype=bool)
    if mask.ndim != 1:
        raise ValueError("Expected one activity stream")
    return np.flatnonzero(np.diff(mask, prepend=False, append=False)).reshape(-1, 2)


def match(reference, predicted, collar):
    if type(collar) is not int or collar < 0:
        raise ValueError("Invalid boundary tolerance")
    pairs = []
    i, j = 0, 0
    while i < len(reference) and j < len(predicted):
        a, b = reference[i]
        left, right = predicted[j]
        if left < a - collar or right < b - collar:
            j += 1
        elif a < left - collar or b < right - collar:
            i += 1
        else:
            pairs.append((i, j))
            i += 1
            j += 1
    return pairs


def events(y, p, cut, collar, lag, wall=False):
    if (
        p.ndim != 1
        or p.shape != y.shape
        or not np.isfinite(p).all()
        or not 0 <= cut <= 1
        or type(lag) is not int
        or lag < 0
    ):
        raise ValueError("Misaligned event probabilities")
    valid = y >= 0
    reference = spans(y == 1)
    pred = spans((p >= cut) & valid)
    pairs = match(reference, pred + lag if wall else pred, collar)
    return {
        "valid": int(valid.sum()),
        "reference": len(reference),
        "predicted": len(pred),
        "matched": len(pairs),
        "delay_ticks": [int(pred[j, 0] + lag + 1 - reference[i, 0]) for i, j in pairs],
    }


def combine(rows):
    counts = {
        key: sum(r[key] for r in rows)
        for key in ("valid", "predicted", "reference", "matched")
    }
    hit = counts["matched"]
    predicted = counts["predicted"]
    actual = counts["reference"]
    lags = [x for r in rows for x in r["delay_ticks"]]
    return counts | {
        "precision": hit / max(1, predicted),
        "recall": hit / max(1, actual),
        "f1": 2 * hit / max(1, predicted + actual),
        "false_per_minute": (predicted - hit) * 750 / max(1, counts["valid"]),
        "median_alert_ms": float(80 * np.median(lags)) if lags else None,
        "p95_alert_ms": float(80 * np.quantile(lags, 0.95)) if lags else None,
    }


def tune(recordings, grid, collar):
    if not recordings or not grid:
        raise ValueError("Empty calibration set")

    def key(cut):
        scored = [events(y, p, cut, collar, 0) for y, p in recordings]
        return combine(scored)["f1"], cut

    return max(grid, key=key)


def paired(primary, reference, *, seed, draws):
    a, b = np.asarray(primary, dtype=float), np.asarray(reference, dtype=float)
    if (
        a.ndim != 1
        or not len(a)
        or a.shape != b.shape
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
        or draws < 1
    ):
        raise ValueError("Missing matched teams")
    diff = a - b
    samples = (
        np.random.default_rng(seed)
        .choice(diff, (draws, len(diff)), replace=True)
        .mean(1)
    )
    return {
        "delta": float(diff.mean()),
        "interval": np.quantile(samples, [0.025, 0.975]).tolist(),
        "wins": int((diff > 0).sum()),
        "groups": len(a),
    }


def controls(values, lag):
    if lag < 1:
        raise ValueError("Controls need a positive delay")
    past = np.zeros_like(values)
    past[lag:] = values[:-lag]
    return np.roll(values, lag, axis=0), past
