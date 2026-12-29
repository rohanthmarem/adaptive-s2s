from dataclasses import dataclass

import numpy as np


ARMS = ("constant", "log_position", "hidden", "shuffled")
RIDGES = (2048.0, 256.0, 32.0)
FOLDS = 4
SEED = 29122026
EDGES = (-8, -4, -2, 0, 2, 4, 8)
OFFSETS = np.arange(-8, 8.5, 0.5)
VOCAB = 248320
STOPS = (248046, 248044)
CAP = 192
MIN_CONTENT = 8
MAX_BOOST = 8.0
BLOCK = 4096
OPTIONS = {"maxiter": 200, "maxls": 40, "maxcor": 12, "ftol": 1e-12, "gtol": 1e-6}
GRAD_MAX = 0.005
RISK = {
    "max_premature_fraction": 0.01,
    "max_fold_premature_fraction": 0.02,
    "min_opportunities": 8,
    "min_opportunity_fraction": 0.01,
    "min_opportunity_components": 4,
    "min_rescues": 5,
    "min_rescue_fraction_of_opportunities": 0.05,
}


def _blocks(n):
    for start in range(0, n, BLOCK):
        yield slice(start, min(start + BLOCK, n))


def _array(value, shape, dtype):
    if np.ma.isMaskedArray(value):
        raise ValueError("Masked input")
    x = np.asarray(value)
    if x.shape != shape or x.dtype != dtype:
        raise ValueError(f"Expected {dtype} array with shape {shape}")
    if x.dtype.kind == "f" and any(not np.isfinite(x[s]).all() for s in _blocks(len(x))):
        raise ValueError("Nonfinite evidence")
    return x


def normalize_hidden(h):
    x = np.asarray(h, dtype=np.float32)
    return (x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)).astype(np.float16)


def component_folds(components):
    groups = np.asarray(components)
    if groups.ndim != 1 or groups.dtype.kind not in "iu" or (groups < 0).any():
        raise ValueError("Expected nonnegative component IDs per training query")
    _, first, index, sizes = np.unique(
        groups, return_index=True, return_inverse=True, return_counts=True
    )
    if len(first) < FOLDS:
        raise ValueError("Insufficient disconnected training components")
    load = np.zeros(FOLDS, dtype=np.int64)
    assignment = np.empty(len(first), dtype=np.int64)
    for group in np.lexsort((first, -sizes)):
        slot = load.argmin()
        assignment[group] = slot
        load[slot] += sizes[group]
    return assignment[index]


def stratified_shuffle(position, margin, fold):
    bins = np.searchsorted(EDGES, margin, side="right")
    cells = position * (len(EDGES) + 1) + bins
    order = np.argsort(cells, kind="stable")
    boundaries = np.flatnonzero(np.diff(cells[order])) + 1
    source = np.arange(len(order))
    rng = np.random.Generator(np.random.PCG64(SEED + fold))
    for members in np.split(order, boundaries):
        if len(members) > 1:
            perm = rng.permutation(members)
            source[perm] = np.roll(perm, 1)
    return source


@dataclass(frozen=True)
class _Winners:
    stop_id: np.ndarray
    nonstop_id: np.ndarray
    stop_logit: np.ndarray
    nonstop_logit: np.ndarray

    def stops(self, delta):
        score = self.stop_logit.astype(np.float64) + delta
        return (score > self.nonstop_logit) | (
            (score == self.nonstop_logit) & (self.stop_id < self.nonstop_id)
        )


def _winners(source, active):
    shape = active.shape
    ids = [_array(source[k], shape, np.int64) for k in ("stop_id", "nonstop_id")]
    logits = [_array(source[k], shape, np.float32) for k in ("stop_logit", "nonstop_logit")]
    if (
        not np.array_equal(np.isin(ids[0], STOPS), active)
        or np.isin(ids[1], STOPS).any()
        or ((ids[1] < 0) & active).any()
        or (ids[1] >= VOCAB).any()
        or any((a[~active] != -1).any() for a in ids)
        or any(a[~active].any() for a in logits)
    ):
        raise ValueError("Malformed stop or non-stop winner")
    return _Winners(*ids, *logits)


@dataclass(frozen=True)
class _Training:
    hidden: np.ndarray
    d: np.ndarray
    winners: _Winners
    components: np.ndarray
    folds: np.ndarray
    query: np.ndarray
    position: np.ndarray
    final: np.ndarray
    starts: np.ndarray


def _prepare(train, components):
    groups = np.asarray(components)
    folds = component_folds(groups)
    lengths = _array(train["lengths"], (len(groups), 4), np.int64).ravel()
    if (lengths < 2).any() or (lengths > CAP).any():
        raise ValueError("Need complete answers including their final stop")
    n = int(lengths.sum())
    h = train["hidden"]
    if h.ndim != 2 or not h.shape[1]:
        raise ValueError("Expected flat training states")
    hidden = _array(h, (n, h.shape[1]), np.float16)
    d = _array(train["d"], (n,), np.float32).astype(np.float64)
    winners = _winners(train, np.ones(n, dtype=bool))
    starts = lengths.cumsum() - lengths
    answer = np.repeat(np.arange(len(lengths)), lengths)
    position = np.arange(n) - starts[answer]
    final = position == lengths[answer] - 1
    return _Training(hidden, d, winners, groups, folds, answer // 4, position, final, starts)


def objective(theta, x, d, final, ridge):
    w = theta[1:]
    loss = 0.5 * ridge * (w @ w)
    grad = np.empty_like(theta)
    grad[0] = 0
    grad[1:] = ridge * w
    for s in _blocks(len(d)):
        sign = np.where(final[s], -1.0, 1.0)
        terms = np.logaddexp(0, sign * (d[s] + theta[0] + x[s] @ w))
        loss += 0.25 * terms.sum()
        residual = -0.25 * sign * np.expm1(-terms)
        grad[0] += residual.sum()
        grad[1:] += x[s].T @ residual
    return float(loss), grad


def _design(data, rows, arm, fold, workspace):
    if arm == "constant":
        return np.empty((len(rows), 0)), {}
    if arm == "log_position":
        return np.log1p(data.position[rows])[:, None], {}
    stats = {}
    if arm == "shuffled":
        winners = data.winners
        margin = winners.stop_logit[rows].astype(np.float64) - winners.nonstop_logit[rows]
        take = rows[stratified_shuffle(data.position[rows], margin, fold)]
        groups = data.components[data.query]
        stats = {
            "shuffled_rows": int((rows != take).sum()),
            "cross_component_rows": int((groups[rows] != groups[take]).sum()),
        }
        rows = take
    if workspace is None:
        workspace = np.empty((len(rows), data.hidden.shape[1]), dtype=np.float64)
    x = workspace[: len(rows)]
    for s in _blocks(len(rows)):
        x[s] = data.hidden[rows[s]]
    return x, stats


def _condition(x, d):
    tail = np.exp(-np.abs(d))
    curvature = 0.25 * tail / np.square(1 + tail)
    total = curvature.sum()
    center = curvature @ x / total if total > 1e-10 else x.mean(axis=0)
    x -= center
    diagonal = np.zeros(x.shape[1] + 1)
    diagonal[0] = total
    for s in _blocks(len(x)):
        diagonal[1:] += np.einsum("i,ij,ij->j", curvature[s], x[s], x[s])
    return center, diagonal


def _scaled_objective(scaled, scale, x, d, final, ridge):
    value, grad = objective(scaled / scale, x, d, final, ridge)
    return value, grad / scale


def _train(data, rows, arm, fold, ridges, workspace=None):
    from scipy.optimize import minimize

    x, movement = _design(data, rows, arm, fold, workspace)
    d = data.d[rows]
    final = data.final[rows]
    center, diagonal = _condition(x, d)
    theta = np.zeros(x.shape[1] + 1)
    results = {}
    for ridge in ridges:
        scale = diagonal.copy()
        scale[1:] += ridge
        scale = np.sqrt(np.maximum(scale, 1))
        result = minimize(
            _scaled_objective,
            theta * scale,
            args=(scale, x, d, final, ridge),
            method="L-BFGS-B",
            jac=True,
            options=OPTIONS,
        )
        gradient = result.jac * scale
        gradient[1:] += center * gradient[0]
        maximum = float(np.max(np.abs(gradient)))
        if (
            not result.success
            or not np.isfinite(result.fun)
            or not np.isfinite(result.x).all()
            or not maximum <= GRAD_MAX
        ):
            raise RuntimeError(f"Stop fit failed at {arm}/{fold}/{ridge} with gradient {maximum}")
        theta = result.x / scale
        head = {
            "arm": arm,
            "weight": theta[1:].tolist(),
            "bias": float(theta[0] - center @ theta[1:]),
            "ridge": ridge,
            "offset": None,
        }
        stats = {
            **movement,
            "tokens": len(rows),
            "loss": float(result.fun),
            "gradient_inf": maximum,
            "iterations": int(result.nit),
            "evaluations": int(result.nfev),
        }
        results[ridge] = head, stats
    return results


def _score(hidden, position, head, rows=None):
    arm = head["arm"]
    expected = {
        "constant": 0,
        "log_position": 1,
        "hidden": hidden.shape[1],
        "shuffled": hidden.shape[1],
    }
    weight = np.asarray(head["weight"], dtype=np.float64)
    if arm not in expected or weight.shape != (expected[arm],):
        raise ValueError("Incompatible stop head")
    n = len(position) if rows is None else len(rows)
    result = np.full(n, head["bias"], dtype=np.float64)
    if arm == "log_position":
        result += weight[0] * np.log1p(position if rows is None else position[rows])
    elif arm != "constant":
        for s in _blocks(n):
            x = hidden[s if rows is None else rows[s]]
            result[s] += np.einsum("ij,j->i", x, weight, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite end-of-turn score")
    return result


def _boost(score, offset, eligible):
    if offset is None:
        return np.zeros(score.shape, dtype=np.float32)
    if not np.isfinite(offset):
        raise ValueError("Expected a finite calibration offset")
    return np.where(eligible, np.clip(score + offset, 0, MAX_BOOST), 0).astype(np.float32)


def stop_delta(hidden, n_content, head, nonblank):
    position = np.asarray(n_content)
    valid = _array(nonblank, position.shape, np.bool_)
    h = np.asarray(hidden)
    if (
        h.ndim != position.ndim + 1
        or h.shape[:-1] != position.shape
        or position.dtype.kind not in "iu"
        or (position < 0).any()
        or (position >= CAP).any()
    ):
        raise ValueError("Expected normalized states and aligned prefix lengths")
    scores = _score(h.reshape(-1, h.shape[-1]), position.ravel(), head)
    eligible = valid & (position >= MIN_CONTENT)
    return _boost(scores.reshape(position.shape), head["offset"], eligible)


def shifted_stops(pair, delta):
    pair = np.asarray(pair, dtype=np.float64)
    delta = np.asarray(delta, dtype=np.float32)
    if (
        pair.shape != (*delta.shape, 2)
        or not np.isfinite(pair).all()
        or not ((delta >= 0) & (delta <= MAX_BOOST)).all()
    ):
        raise ValueError("Expected a pair of stop logits and one bounded boost per decision")
    return pair + delta[..., None]


def nll_change(d, final, delta):
    d = np.asarray(d, dtype=np.float64)
    sign = np.where(final, -1.0, 1.0)
    return np.logaddexp(0, sign * (d + delta)) - np.logaddexp(0, sign * d)


def _assess(data, score, offset):
    eligible = data.position >= MIN_CONTENT
    delta = _boost(score, offset, eligible)
    native = data.winners.stops(0)
    added = data.winners.stops(delta) & ~native
    before = np.logical_or.reduceat(added & ~data.final, data.starts)
    reachable = ~np.logical_or.reduceat(native, data.starts)
    possible = data.winners.stops(MAX_BOOST) & eligible
    opportunity = reachable & possible[data.final]
    rescued = reachable & ~before & added[data.final]
    per_fold = np.repeat(data.folds, 4)
    early_by_fold = np.bincount(per_fold[before], minlength=FOLDS)
    risk = early_by_fold / np.bincount(per_fold, minlength=FOLDS)
    count = len(data.starts)
    opportunities = int(opportunity.sum())
    groups = len(np.unique(np.repeat(data.components, 4)[opportunity]))
    early, gains = int(before.sum()), int(rescued.sum())
    change = float(nll_change(data.d, data.final, delta).sum() / count)
    return {
        "offset": offset,
        "answers": count,
        "opportunities": opportunities,
        "opportunity_components": groups,
        "premature": early,
        "premature_by_fold": early_by_fold.tolist(),
        "max_fold_premature_fraction": float(risk.max()),
        "rescues": gains,
        "net": gains - early,
        "shifted_nll_change": change,
        "admissible": bool(
            early / count <= RISK["max_premature_fraction"]
            and risk.max() <= RISK["max_fold_premature_fraction"]
            and opportunities >= RISK["min_opportunities"]
            and opportunities / count >= RISK["min_opportunity_fraction"]
            and groups >= RISK["min_opportunity_components"]
            and gains >= RISK["min_rescues"]
            and gains >= RISK["min_rescue_fraction_of_opportunities"] * opportunities
            and gains > early
            and change <= 0
        ),
    }


def _cv_metrics(data, score):
    s = data.d + score
    terms = np.logaddexp(0, np.where(data.final, -s, s))
    per_query = np.bincount(data.query, weights=terms) / 4
    return {
        "nll": float(per_query.mean()),
        "fold_nll": [float(per_query[data.folds == i].mean()) for i in range(FOLDS)],
    }


def _arm(data, arm, workspace):
    ridges = (0.0,) if arm == "constant" else RIDGES
    scores = {r: np.full_like(data.d, np.nan) for r in ridges}
    optimizers = {r: [] for r in ridges}
    fold_ids = data.folds[data.query]
    for fold in range(FOLDS):
        kept, held = np.flatnonzero(fold_ids != fold), np.flatnonzero(fold_ids == fold)
        fitted = _train(data, kept, arm, fold, ridges, workspace)
        for ridge, (head, stats) in fitted.items():
            scores[ridge][held] = _score(data.hidden, data.position, head, held)
            optimizers[ridge].append(stats)
    if any(not np.isfinite(values).all() for values in scores.values()):
        raise ValueError("Incomplete cross-fitted training scores")
    cv = {
        r: {"ridge": r, **_cv_metrics(data, scores[r]), "fits": optimizers[r]}
        for r in ridges
    }
    best = min(ridges, key=lambda r: (cv[r]["nll"], -r))
    grid = [_assess(data, scores[best], float(c)) for c in OFFSETS]
    selected = min(
        (m for m in grid if m["admissible"]),
        key=lambda m: (-m["net"], -m["rescues"], m["shifted_nll_change"], m["offset"]),
        default=None,
    )
    rows = np.arange(len(data.d))
    head, refit = _train(data, rows, arm, FOLDS, (best,), workspace)[best]
    if selected is not None:
        head["offset"] = selected["offset"]
    score = _score(data.hidden, data.position, head)
    refit["safety"] = _assess(data, score, head["offset"])
    return head, {
        "cv": cv[best],
        "candidates": list(cv.values()),
        "offsets": grid,
        "selected": selected,
        "refit": refit,
    }


def _fit(data):
    heads, arms = {}, {}
    workspace = np.empty(data.hidden.shape, dtype=np.float64)
    for arm in ARMS:
        heads[arm], arms[arm] = _arm(data, arm, workspace)
    native = _cv_metrics(data, np.zeros_like(data.d))
    controls = [a for a in ARMS if a != "hidden"]
    best = min(controls, key=lambda a: arms[a]["cv"]["nll"])
    primary, comparator = arms["hidden"], arms[best]["cv"]
    hidden = primary["cv"]
    wins = sum(a < b for a, b in zip(hidden["fold_nll"], comparator["fold_nll"], strict=True))
    checks = {
        "beats_native": hidden["nll"] < native["nll"],
        "beats_controls": hidden["nll"] < comparator["nll"],
        "fold_wins": wins >= 3,
        "oof_admissible": primary["selected"] is not None,
        "refit_admissible": primary["refit"]["safety"]["admissible"],
    }
    return heads, {
        "queries": len(data.components),
        "components": len(np.unique(data.components)),
        "fold_queries": np.bincount(data.folds).tolist(),
        "answers": len(data.starts),
        "tokens": len(data.d),
        "native": native,
        "arms": arms,
        "best_control": best,
        "wins": wins,
        "checks": checks,
        "passed": all(checks.values()),
    }


def fit(train, components):
    if np.shape(components) != (271,) or np.shape(train["lengths"]) != (271, 4):
        raise ValueError("Expected the registered 271-query training export")
    data = _prepare(train, components)
    if data.hidden.shape != (122203, 1024):
        raise ValueError("Expected all 122203 registered training decisions")
    return _fit(data)


def replay(trace, head, nonblank):
    source = trace["generated"]
    if source.ndim != 3 or not len(source) or source.shape[1:] != (5, CAP):
        raise ValueError("Expected the five recorded paths with their full decision axis")
    shape = source.shape
    ids = _array(source, shape, np.int64)
    visible = _array(nonblank, shape, np.bool_)
    active = ids != -1
    winners = _winners(trace, active)
    native = winners.stops(0) & active
    expected = np.where(native, winners.stop_id, winners.nonstop_id)
    if (
        visible[..., 0].any()
        or not active[..., 0].all()
        or not np.array_equal(active[..., 1:], (active & ~native)[..., :-1])
        or not np.array_equal(ids, expected)
    ):
        raise ValueError("Incomplete trace or mismatched original argmax")
    h = trace["hidden"]
    if h.ndim != 4 or h.shape[:-1] != shape or not h.shape[-1]:
        raise ValueError("Expected aligned normalized hidden states")
    h = _array(h, h.shape, np.float16)
    if any(h[i][~active[i]].any() for i in range(len(h))):
        raise ValueError("Nonzero hidden suffix")
    position = np.broadcast_to(np.arange(CAP), shape)
    eligible = active & visible & (position >= MIN_CONTENT)
    delta = stop_delta(h, position, head, eligible)
    stop = winners.stops(delta) & active
    first = np.where(stop, position, CAP).min(axis=-1)
    assisted = ((stop & ~native) & (position == first[..., None])).any(-1)
    generated = np.where(position < first[..., None], ids, -1)
    generated = np.where(position == first[..., None], winners.stop_id, generated)
    return {
        "generated": generated,
        "content_length": first,
        "native": (first < CAP) & ~assisted,
        "assisted": assisted,
        "capped": first == CAP,
        "opportunity": (eligible & ~native & winners.stops(MAX_BOOST)).any(-1),
    }
