import hashlib

import numpy as np

from inkling_duplex.reasoning_gain import (
    covariates, finite, geometry, inputs, nuisance, projected, standardized,
)
from inkling_duplex.tone_router import route_tone


def _learn(x, state, name, cap=6):
    state[name + "_mean"] = x.mean(0)
    state[name + "_sd"] = np.maximum(x.std(0), 1e-8)
    return standardized(x, state, name, cap)


def factors(x, y, ticks):
    n = len(x)
    x, y = finite(x, (n, 960)), finite(y, (n, 8))
    if n < 35:
        raise ValueError("Too few unique training turns")
    state = {}
    other = covariates(y)
    z = _learn(nuisance(other, ticks), state, "adjust")
    design_matrix = np.column_stack((np.ones(n), z))
    train = _learn(x, state, "voice")
    state["regression"] = np.linalg.lstsq(design_matrix, train, rcond=1e-8)[0]
    residual = train - design_matrix @ state["regression"]
    _, singular, vt = np.linalg.svd(residual, full_matrices=False)
    if singular[15] <= 1e-8:
        raise ValueError("Too few identifiable voice directions")
    axes = vt[:16].T.copy()
    axes *= np.sign(axes[np.argmax(np.abs(axes), axis=0), np.arange(16)])
    state["axes"] = axes
    _learn(residual @ axes, state, "pc", 4)
    _learn(other, state, "control", 4)
    return state, *inputs(x, y, ticks, state)


def secants(values):
    table = finite(values, (33, 2))
    return table[0], (table[1::2] - table[2::2]).T / 2


def qualify_slopes(margin, state):
    margin = finite(margin, (len(margin), 16))
    kept = margin @ finite(state["projector"], (16, 16))
    power = float(np.square(kept).sum(axis=1).mean())
    source = float(np.square(margin).sum(axis=1).mean())
    if not np.isfinite([power, source]).all():
        raise ValueError("Nonfinite slope energy")
    rms = power ** 0.5
    fraction = power / source if source else 0.0
    return {
        "rms": rms, "retained": fraction, "unprojected_rms": source ** 0.5,
        "passed": bool(rms >= 1e-5 and fraction >= 1e-3),
    }


def design(directions, features):
    n = len(features)
    j = finite(directions, (n, 3, 16))
    z = finite(features, (n, 16))
    scale = np.maximum(np.sqrt(np.square(j).sum(axis=2).mean(0)), 1e-8)
    multipliers = np.sqrt([1.0, 0.1, 0.1]) / scale
    weighted = j * multipliers[None, :, None]
    a = weighted[:, :, :, None] * z[:, None, None, :]
    return a.reshape(n * 3, 256), np.tile([0.25, 0.0, 0.0], n)


def ridge(directions, features):
    a, targets = design(directions, features)
    n = len(features)
    gram = a.T @ a / n + np.eye(256) * 0.01
    rhs = a.T @ targets / n
    weights = np.linalg.solve(gram, rhs)
    residual = np.linalg.norm(gram @ weights - rhs) / max(1e-12, np.linalg.norm(rhs))
    if not np.isfinite(weights).all() or not residual <= 1e-8:
        raise ValueError("Ridge normal equation failed")
    return weights.reshape(16, 16), {
        "residual": float(residual), "frobenius": float(np.linalg.norm(weights)),
        "loss": float(np.square(a @ weights - targets).sum() / n + 0.01 * (weights @ weights)),
    }


def shuffled_rows(pairs):
    def key(i):
        left, right = pairs[i]
        return hashlib.sha256(f"P86/shuffle/{left}/{right}".encode("ascii")).digest()

    flip = sorted(range(len(pairs)), key=key)[:len(pairs) // 2]
    result = pairs.copy()
    result[flip] = result[flip, ::-1]
    return result


def nonlinear(rows):
    a = np.array(rows, dtype=np.float64)
    if not len(a) or a.shape != (len(a), 3) or not np.isfinite(a).all():
        raise ValueError("Incomplete nonlinear check")
    base, gain, swapped = a.mean(0).tolist()
    return {
        "n": len(a), "hard": base, "gain": gain, "swap": swapped,
        "gain_minus_hard": gain - base, "gain_minus_swap": gain - swapped,
        "passed": gain - base > 1e-6 and gain - swapped > 1e-6,
    }


def slope_table(blocks, n):
    if len(blocks) != 4 * n:
        raise ValueError("Missing slope cell")
    gains = blocks[0]["gains"]
    base = np.empty((n, 4, 2))
    slope = np.empty((n, 4, 2, 16))
    for i, block in enumerate(blocks):
        cell, code = divmod(i, 4)
        if (block["cell"], block["code"]) != (cell, code) or not np.array_equal(block["gains"], gains):
            raise ValueError("Changed P40 gains or cell order")
        base[cell, code], slope[cell, code] = secants(block["scores"])
    if np.any(base > 0):
        raise ValueError("Invalid teacher baseline")
    return gains, base, slope


def fit(train, blocks):
    gains, base, slope = slope_table(blocks, len(train["cells"]))
    system = geometry(gains)
    pairs = train["pairs"]
    left = pairs.ravel()
    right = pairs[:, ::-1].ravel()
    code = route_tone(train["y"]).codes[left]
    own = slope[train["cell"][left], code]
    other = slope[train["cell"][right], code]
    margin = own[:, 0] - other[:, 0]
    result = {"gate": qualify_slopes(margin, system), "rank": system["rank"], "radius": system["radius"]}
    if not result["gate"]["passed"]:
        return {"report": result}
    controls = np.stack((margin, (own[:, 0] + other[:, 0]) / 2, own[:, 1]), axis=1)
    projected_slopes = controls @ system["projector"]
    state, z, logits = factors(train["x"], train["y"], train["ticks"])
    state.update(system)
    for name, inputs_ in (
        ("gain", z[left]), ("logits", logits[left]), ("shuffled", z[shuffled_rows(pairs).ravel()]),
    ):
        state[name], info = ridge(projected_slopes, inputs_)
        v = z if name != "logits" else logits
        changes = projected(v @ state[name].T, state)
        size = np.linalg.norm(changes, axis=1)
        residual = np.abs(changes @ (np.eye(16) - system["projector"])).max()
        info["peak_orthogonal_error"] = float(residual)
        info["peak_size"] = float(size.max())
        info["mean_size"] = float(size.mean())
        info["saturated"] = int(np.sum(size >= system["radius"] * (1 - 1e-6)))
        if residual > 1e-6 * system["radius"] or size.max() > system["radius"] * (1 + 1e-6):
            raise ValueError("Forbidden gain span or radius")
        result[name] = info
    return {"state": state, "base": base, "report": result}
