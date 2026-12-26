import numpy as np

from scripts.v6_libri_data import CFG


def moment(values, target):
    if values.ndim != 2 or target.shape != (len(values),):
        raise ValueError("Unaligned training words")
    raw = np.column_stack((np.ones(len(target)), values, target))
    return raw.T @ raw


def affine(matrix, penalty):
    n = matrix[0, 0]
    if n <= 0 or penalty <= 0 or not np.isfinite(matrix).all():
        raise ValueError("Invalid training moments")
    means = matrix[0, 1:] / n
    covariance = matrix[1:, 1:] / n - np.outer(means, means)
    variance = np.diag(covariance)[:-1]
    keep = variance > 1e-12
    weights = np.zeros(len(keep))
    if keep.any():
        active = covariance[:-1, :-1][keep][:, keep] + penalty * np.diag(variance[keep])
        weights[keep] = np.linalg.solve(active, covariance[:-1, -1][keep])
    return weights, float(means[-1] - means[:-1] @ weights)


def spans(lengths, size):
    n = np.array(lengths)
    if (n.ndim != 1 or not n.size or n.sum() != size or (n < 1).any()
            or not np.issubdtype(n.dtype, np.integer)):
        raise ValueError("Missing or reordered word spans")
    return n, np.cumsum(n) - n


def rotate(x, lengths):
    n, starts = spans(lengths, len(x))
    order = np.arange(len(x)) - 1
    order[starts] += n
    return x[order]


def pearson(y, score):
    if not len(y):
        return None
    a, b = y - y.mean(), score - score.mean()
    norm = np.sqrt((a @ a) * (b @ b))
    return float(a @ b / norm) if norm > 0 else None


def metrics(target, scores, lengths, listeners):
    y = np.asarray(target, dtype=np.float64)
    p = np.asarray(scores, dtype=np.float64)
    n, start = spans(lengths, len(y))
    votes = np.array(listeners)
    if (votes.shape != n.shape or np.any(votes < 1) or p.shape != y.shape or p.ndim != 1
            or not np.isfinite(p).all() or not np.all((y >= 0) & (y <= 1))):
        raise ValueError("Invalid listener task")
    large = np.repeat(votes >= 4, n)
    best = np.maximum.reduceat(y, start)
    picked = start + np.array([np.argmax(p[i:i + k]) for i, k in zip(start, n, strict=True)])
    has_vote = best > 0

    def center(a):
        return a - np.repeat(np.add.reduceat(a, start) / n, n)

    return {
        "words": len(y), "turns": len(n), "pearson": pearson(y, p),
        "within_pearson": pearson(center(y), center(p)),
        "four_plus_words": int(large.sum()), "four_plus_pearson": pearson(y[large], p[large]),
        "has_vote": int(has_vote.sum()),
        "top1_hit": float((y[picked][has_vote] == best[has_vote]).mean()) if has_vote.any() else None,
        "top1_mass": float(y[picked].mean()), "chance_mass": float(np.mean(np.add.reduceat(y, start) / n)),
    }


def uncertainty(old, new):
    if old.keys() != new.keys() or not old:
        raise ValueError("Unpaired reader scores")
    design = CFG["confidence"]
    samples = np.random.default_rng(design["seed"]).integers(len(old), size=(design["draws"], len(old)))
    x, y = [np.array([data[key]["pearson"] for key in sorted(old)], dtype=float) for data in (old, new)]
    if not np.isfinite(x + y).all():
        raise ValueError("Unscored reader")

    def interval(values):
        return np.quantile(values[samples].mean(axis=1), [.025, .975]).tolist()

    return {"readers": len(y), "wins": int((y > x).sum()), "mean": float(y.mean()), "ci95": interval(y),
            "delta": float((y - x).mean()), "delta95": interval(y - x)}


def crossfit(readers, read, width):
    if len(set(readers)) != len(readers) or len(readers) < 2:
        raise ValueError("Expected multiple distinct readers")
    penalty = CFG["fit"]["penalty_per_row"]
    total = original = 0.
    for reader in readers:
        x, y, train, _ = read(reader)
        total += moment(x, y)
        for left in range(0, len(x), 512):
            part = slice(left, left + 512)
            keep = train[part]
            original += moment(x[part][keep], y[part][keep])
        del x
    base, intercept = affine(original, penalty)
    del original
    result = {}
    for reader in readers:
        x, y, _, lengths = read(reader)
        coefficients, bias = affine(total - moment(x, y), penalty)
        surface = x[:, :width] @ coefficients[:width] + bias
        sound = x[:, width:] @ coefficients[width:]
        result[reader] = {"held": surface + sound, "swap": surface + rotate(sound, lengths),
                          "authors": x @ base + intercept}
        del x
    return result
