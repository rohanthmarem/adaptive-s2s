from copy import copy
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from inkling_duplex.tone_router import route_tone


SITES = tuple((layer, name) for layer in (19, 23) for name in ("v_proj", "o_proj"))
ARMS = ("hard", "soft", "gain", "logits", "shuffled", "swap")


def finite(x, shape):
    if (
        not isinstance(x, np.ndarray) or np.ma.isMaskedArray(x) or x.shape != shape
        or x.dtype.kind != "f" or not np.isfinite(x).all()
    ):
        raise ValueError(f"Expected finite floating array {shape}")
    return x.astype(np.float64, copy=False)


def geometry(gains):
    native = finite(gains, (4, 16))
    centered = native - native.mean(0)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    rank = int(np.count_nonzero(s > max(1.0, float(s[0])) * 1e-6))
    if not 1 <= rank <= 3:
        raise ValueError("Degenerate P40 gain geometry")
    return {
        "codes": native.copy(), "projector": np.eye(16) - vt[:rank].T @ vt[:rank],
        "rank": rank, "radius": 0.5 * float(np.sqrt(np.square(centered).sum() / 4)),
    }


@dataclass(frozen=True, slots=True, eq=False)
class GainToken:
    code: int
    delta: np.ndarray

    def __post_init__(self):
        if not isinstance(self.code, Integral) or isinstance(self.code, bool) or not 0 <= self.code < 4:
            raise ValueError("Invalid hard tone")
        value = finite(self.delta, (4, 4)).astype(np.float32)
        finite(value, (4, 4))
        object.__setattr__(self, "code", int(self.code))
        object.__setattr__(self, "delta", np.frombuffer(value.tobytes(), np.float32).reshape(4, 4))

    def swap(self, other):
        if not isinstance(other, GainToken):
            raise ValueError("Expected a donor token")
        return GainToken(self.code, other.delta)


def projected(changes, state):
    direction = finite(changes, (len(changes), 16)) @ finite(state["projector"], (16, 16))
    norm = np.linalg.norm(direction, axis=1, keepdims=True)
    radius = float(state["radius"])
    if not 0 < radius < np.inf or not np.isfinite(norm).all():
        raise ValueError("Invalid gain radius")
    return (radius * direction / np.maximum(norm, 1.0)).astype(np.float32)


def standardized(x, state, name, cap=6):
    n = x.shape[1]
    mean = finite(state[name + "_mean"], (n,))
    scale = finite(state[name + "_sd"], (n,))
    if np.any(scale < 1e-8):
        raise ValueError("Invalid gain input scale")
    return np.clip((x - mean) / scale, -cap, cap)


def covariates(y):
    y = finite(y, (len(y), 8))
    centered = y - y.mean(axis=1, keepdims=True)
    probs = np.exp(y - y.max(axis=1, keepdims=True))
    return np.column_stack((centered, probs / probs.sum(axis=1, keepdims=True)))


def nuisance(other, ticks):
    if (
        not isinstance(ticks, np.ndarray) or np.ma.isMaskedArray(ticks)
        or ticks.shape != (len(other),) or ticks.dtype.kind not in "iu" or np.any(ticks < 1)
    ):
        raise ValueError("Expected positive integer tick lengths")
    return np.column_stack((other, np.log(ticks.astype(np.float64))))


def inputs(x, y, ticks, state):
    x = finite(x, (len(y), 960))
    other = covariates(y)
    regressors = standardized(nuisance(other, ticks), state, "adjust")
    features = standardized(x, state, "voice")
    residual = features - np.column_stack((np.ones(len(y)), regressors)) @ finite(
        state["regression"], (18, 960)
    )
    voice = residual @ finite(state["axes"], (960, 16))
    return standardized(voice, state, "pc", 4) / 4, standardized(other, state, "control", 4) / 4


def _features(vector960, logits8, ticks, state):
    if not isinstance(ticks, Integral) or isinstance(ticks, bool) or ticks < 1:
        raise ValueError("Invalid turn clock")
    x = finite(vector960, (960,))[None]
    y = finite(logits8, (8,))[None]
    voice, logits = inputs(x, y, np.array([int(ticks)]), state)
    return route_tone(y), voice, logits


def _learned(code, feature, state, arm):
    direction = feature @ finite(state[arm], (16, 16)).T
    return GainToken(code, projected(direction, state).reshape(4, 4))


def prepare(vector960, logits8, ticks, state):
    route, voice, _ = _features(vector960, logits8, ticks, state)
    return _learned(int(route.codes[0]), voice, state, "gain")


def prepare_controls(vector960, logits8, ticks, state):
    route, voice, control = _features(vector960, logits8, ticks, state)
    code = int(route.codes[0])
    weights = route.weights[0].astype(np.float64)
    gains = finite(state["codes"], (4, 16))
    soft = (weights / weights.sum()) @ gains
    return {
        "hard": GainToken(code, np.zeros((4, 4))),
        "soft": GainToken(code, (soft - gains[code]).reshape(4, 4)),
        "gain": _learned(code, voice, state, "gain"),
        "logits": _learned(code, control, state, "logits"),
        "shuffled": _learned(code, voice, state, "shuffled"),
    }


@dataclass(frozen=True, slots=True)
class _Bound:
    generator: object
    code: int

    def stream(self, prompt_ids, stops, cap):
        return self.generator.stream(prompt_ids, self.code, stops, cap)


class GainDecoder:
    def __init__(self, generator):
        if generator._mode != "context" or tuple(generator._weights) != SITES:
            raise ValueError("Expected contextual P40 attention sites in order")
        self.original = generator
        self._generation = generator._generation

    def _current(self):
        owner = self.original
        return owner._generation is self._generation and (owner._current is None or owner._current())

    def gains(self):
        values = [np.asarray(self.original._weights[site][1]) for site in SITES]
        if any(x.dtype != np.float32 or x.shape != (4, 4) for x in values):
            raise ValueError("Unexpected gain layout")
        return finite(np.concatenate(values, axis=1), (4, 16)).astype(np.float32)

    def bind(self, token):
        if not self._current():
            raise RuntimeError("Stale P40 generator")
        if not isinstance(token, GainToken):
            raise ValueError("A turn must bind an immutable gain token")
        owner = self.original
        view = copy(owner)
        if view is owner:
            raise ValueError("Expected a private P40 view")
        view._current = self._current
        view._weights = {
            site: (owner._weights[site][0], owner._weights[site][1] + owner._mx.array(token.delta[i])[None, :])
            for i, site in enumerate(SITES)
        }
        return _Bound(view, token.code)
