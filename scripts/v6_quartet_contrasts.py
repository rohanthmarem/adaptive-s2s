from itertools import permutations

import numpy as np

MARGIN = 1e-6
MAX_BATCH_ELEMENTS = 1_000_000
REQUIRED = {"context", "static", "shuffled", "zero"}
PAIRED = ("both", "top1", "diagonal")
ROWS = np.arange(4)
OFF_DIAGONAL = ~np.eye(4, dtype=bool)
FIRST, SECOND = np.triu_indices(4, 1)
ALTERNATIVES = np.array(list(permutations(range(4))))[1:]
DERANGEMENTS = ALTERNATIVES[(ALTERNATIVES != ROWS).all(axis=1)]


def _scaled_mean(x, axis=0):
    scale = np.maximum(1.0, np.abs(x).max(axis=axis))
    return (x / np.expand_dims(scale, axis)).mean(axis=axis) * scale


def _grade(scores):
    own = scores.diagonal(axis1=1, axis2=2)
    gaps = own[:, :, None] - scores
    top = (gaps[:, OFF_DIAGONAL].reshape(-1, 4, 3) > MARGIN).all(axis=2)
    first, second = gaps[:, FIRST, SECOND], gaps[:, SECOND, FIRST]
    assignment_leads = (gaps[:, ROWS, ALTERNATIVES] / 4).sum(axis=2)
    return {
        "top1": top.mean(axis=1),
        "all4": top.all(axis=1),
        "both": ((first > MARGIN) & (second > MARGIN)).mean(axis=1),
        "direction": (first / 2 + second / 2 > MARGIN / 2).mean(axis=1),
        "assignment": (assignment_leads > MARGIN / 4).all(axis=1),
        "diagonal": _scaled_mean(own, axis=1),
        "off_diagonal": _scaled_mean(scores[:, OFF_DIAGONAL], axis=1),
    }


def _panel(arms, queries, domain):
    low, high = (-np.inf, 0) if domain == "likelihood" else (0, 100)
    rows = {}
    for name, x in arms.items():
        if (
            not isinstance(x, np.ndarray)
            or np.ma.isMaskedArray(x)
            or x.dtype.type not in (np.float32, np.float64)
            or x.shape != (queries, 4, 4)
            or not np.isfinite(x).all()
            or x.min() < low
            or x.max() > high
        ):
            raise ValueError(f"Invalid {domain} scores for {name}")
        rows[name] = _grade(np.asarray(x, dtype=np.float64))

    context = np.asarray(arms["context"], dtype=np.float64)
    variants = [_grade(context[:, order, :]) for order in DERANGEMENTS]
    rows["permuted"] = {
        key: _scaled_mean(np.stack([v[key] for v in variants])) for key in rows["context"]
    }
    return rows


def _paired_intervals(differences, group, counts, draws, seed):
    values = np.column_stack(tuple(differences.values()))
    scale = np.maximum(1.0, np.abs(values).max(axis=0))
    values /= scale
    clusters, columns = len(counts), values.shape[1]
    totals = np.zeros((clusters, columns))
    np.add.at(totals, group, values)
    rng = np.random.default_rng(seed)
    estimates = np.empty((draws, columns))
    batch = max(1, MAX_BATCH_ELEMENTS // totals.size)
    for start in range(0, draws, batch):
        block = estimates[start : start + batch]
        selection = rng.integers(clusters, size=(len(block), clusters))
        retained = counts[selection].sum(axis=1)
        block[:] = totals[selection].sum(axis=1) / retained[:, None]
    bounds = np.quantile(estimates, [0.025, 0.975], axis=0, method="linear")
    return np.vstack((values.mean(axis=0), bounds)).T * scale[:, None]


def summarize(likelihood, overlap, components, *, draws=10000, seed=291780):
    if (
        not isinstance(likelihood, dict)
        or not isinstance(overlap, dict)
        or likelihood.keys() != overlap.keys()
        or not REQUIRED.issubset(likelihood)
        or "permuted" in likelihood
        or any(type(name) is not str for panel in (likelihood, overlap) for name in panel)
    ):
        raise ValueError("Expected matching named arms with permuted reserved for the control")
    if (
        not isinstance(components, np.ndarray)
        or np.ma.isMaskedArray(components)
        or components.dtype.type is not np.int64
        or components.ndim != 1
        or (components < 0).any()
    ):
        raise ValueError("Expected a vector of nonnegative int64 component IDs")
    _, group, counts = np.unique(components, return_inverse=True, return_counts=True)
    if len(counts) < 2:
        raise ValueError("At least two components are required")
    for name, value, minimum in (("draws", draws, 1), ("seed", seed, 0)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"Expected integer {name} >= {minimum}")

    result = {
        "queries": len(components),
        "components": len(counts),
        "draws": int(draws),
        "seed": int(seed),
        "margin": MARGIN,
    }
    differences = {}
    for domain, arms in (("likelihood", likelihood), ("overlap", overlap)):
        rows = _panel(arms, len(components), domain)
        result[domain] = {
            "arms": {
                name: {key: float(_scaled_mean(x)) for key, x in metrics.items()}
                for name, metrics in rows.items()
            },
            "paired": {name: {} for name in rows if name != "context"},
        }
        for name in result[domain]["paired"]:
            for key in PAIRED:
                differences[domain, name, key] = rows["context"][key] - rows[name][key]

    intervals = _paired_intervals(differences, group, counts, int(draws), int(seed))
    for (domain, name, key), (delta, low, high) in zip(differences, intervals, strict=True):
        result[domain]["paired"][name][key] = {
            "delta": float(delta),
            "low": float(low),
            "high": float(high),
        }
    return result
