from dataclasses import dataclass
from numbers import Integral
from typing import NamedTuple, Protocol, Sequence

import numpy as np

from inkling_duplex.reasoning_gain import finite, inputs, projected
from inkling_duplex.tone_router import route_tone


ACTIONS = ("earlier", "current", "retake")
GOAL_COLUMNS = (4, 3, 5, 0)
WIDTH = 1024
BLOCK = 24
RANK = 16
VOCAB = 248320
ORDINARY = 248044


def _capture(value, shape):
    data = finite(value, shape).astype(np.float32)
    finite(data, shape)
    return np.frombuffer(data.tobytes(), np.float32).reshape(shape)


@dataclass(frozen=True, slots=True, eq=False)
class Take:
    vector960: np.ndarray
    logits8: np.ndarray
    ticks: int

    def __post_init__(self):
        if not isinstance(self.ticks, Integral) or isinstance(self.ticks, bool) or not 1 <= self.ticks <= 64:
            raise ValueError("Expected 1 to 64 complete 80 ms ticks")
        object.__setattr__(self, "ticks", int(self.ticks))
        object.__setattr__(self, "vector960", _capture(self.vector960, (960,)))
        object.__setattr__(self, "logits8", _capture(self.logits8, (8,)))


class Dispatch(NamedTuple):
    token_id: int
    action: str | None


class Session(Protocol):
    def encode(self, prompt_ids: Sequence[int]) -> np.ndarray: ...

    def argmax(self, states: np.ndarray) -> np.ndarray: ...


def action_ids(ids):
    values = tuple(ids)
    if len(values) != 3 or len(set(values)) != 3 or any(
        not isinstance(t, Integral) or isinstance(t, bool) or not 0 <= t < ORDINARY for t in values
    ):
        raise ValueError("Expected three distinct ordinary command IDs")
    return tuple(map(int, values))


def prompt(ids):
    values = tuple(ids)
    if not 0 < len(values) <= 224 or any(
        not isinstance(t, Integral) or isinstance(t, bool)
        or not 0 <= t < VOCAB or t in (248044, 248070, 248071, 248076)
        for t in values
    ):
        raise ValueError("Invalid text-only prompt")
    return tuple(map(int, values))


def commands(tokens, ids):
    valid = action_ids(ids)
    values = np.asarray(tokens)
    if values.dtype.kind not in "iu" or (values < -1).any() or (values >= VOCAB).any():
        raise ValueError("Invalid vocabulary output")
    result = np.full(values.shape, -1, dtype=np.int8)
    for i, token in enumerate(valid):
        result[values == token] = i
    return result


def raw_views(x, y, ticks, factors, gain=None, prosody=None):
    n = len(ticks)
    y = finite(y, (n, 8))
    if not n or ticks.shape != (n,) or ticks.dtype.kind not in "iu" or not ((ticks >= 1) & (ticks <= 64)).all():
        raise ValueError("Invalid take count or clock")
    z, _ = inputs(x, y, ticks, factors)
    centered = y - y.mean(1, keepdims=True)
    hard = np.eye(4)[route_tone(y).codes]
    result = {
        "full": np.column_stack((centered, z)),
        "hard": hard,
        "logits": centered,
        "text": np.zeros((n, BLOCK)),
    }
    if gain is not None:
        old, _ = inputs(x, y, ticks, gain)
        delta = projected(old @ finite(gain["gain"], (16, 16)).T, gain)
        result["gain"] = np.column_stack((hard, delta))
    if prosody is not None:
        result["prosody"] = finite(prosody, (n, 20))
    return result


def moments(value):
    x = finite(value, value.shape)
    if x.ndim != 2 or not len(x):
        raise ValueError("Expected a nonempty feature table")
    return {"mean": x.mean(0), "scale": np.maximum(x.std(0), 1e-8)}


def normalize(value, stats, *, clip=True):
    n, d = value.shape
    x = finite(value, (n, d))
    mean, scale = finite(stats["mean"], (d,)), finite(stats["scale"], (d,))
    if np.any(scale < 1e-8):
        raise ValueError("Invalid train-only scale")
    result = (x - mean) / scale
    if clip:
        result = np.clip(result, -6, 6)
    return result.astype(np.float32)


def block(value, stats):
    n, d = value.shape
    if not 1 <= d <= BLOCK:
        raise ValueError("Unexpected block width")
    result = np.zeros((n, BLOCK), np.float32)
    result[:, :d] = normalize(value, stats)
    return result


def text_features(hidden, stats):
    result = normalize(hidden, stats, clip=False)
    if result.shape[1] != WIDTH:
        raise ValueError("Unexpected Qwen state width")
    result[:, 0] = 1
    return result


def pairs(first, second):
    if first.shape != second.shape or first.ndim != 2 or first.shape[1] != BLOCK:
        raise ValueError("Unaligned take features")
    result = np.column_stack((np.ones(len(first), np.float32), first, second)).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite pair")
    return result


def intervene(hidden, text, acoustic, weights):
    if (
        hidden.shape != text.shape or text.shape != (len(text), WIDTH)
        or acoustic.shape != (len(text), 1 + 2 * BLOCK)
        or set(weights) != {"V", "W", "U"}
        or weights["V"].shape != (WIDTH, RANK)
        or weights["W"].shape != (1 + 2 * BLOCK, RANK)
        or weights["U"].shape != (RANK, WIDTH)
    ):
        raise ValueError("Bridge geometry")
    cross = (text @ weights["V"]) * (acoustic @ weights["W"])
    out = hidden.astype(np.float32) + cross @ weights["U"]
    if not np.isfinite(out).all() or np.any(np.abs(out) > np.finfo(np.float16).max):
        raise ValueError("Invalid decoder residual")
    return out.astype(np.float16)


def choose(session: Session, prompt_ids: Sequence[int], previous: Take, current: Take, bridge: dict) -> Dispatch:
    if not isinstance(previous, Take) or not isinstance(current, Take):
        raise ValueError("Two audio takes required")
    ids = action_ids(bridge["tokens"])
    turns = (previous, current)
    full = raw_views(
        np.stack([t.vector960 for t in turns]), np.stack([t.logits8 for t in turns]),
        np.array([t.ticks for t in turns]), bridge["factors"],
    )["full"]
    values = block(full, bridge["moments"]["full"])
    h = _capture(session.encode(prompt(prompt_ids)), (WIDTH,))[None]
    text = text_features(h, bridge["text"])
    state = intervene(h, text, pairs(values[:1], values[1:]), bridge["weights"]["full"])
    tokens = session.argmax(state)
    if tokens.shape != (1,):
        raise ValueError("Single-token dispatch required")
    index = int(commands(tokens, ids)[0])
    return Dispatch(int(tokens[0]), ACTIONS[index] if index >= 0 else None)
