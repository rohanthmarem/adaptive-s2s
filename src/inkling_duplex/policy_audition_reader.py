from typing import Protocol, Sequence

import numpy as np

from inkling_duplex.reasoning_audition import (
    ACTIONS, GOAL_COLUMNS, ORDINARY, WIDTH, Dispatch, Take, action_ids, block, commands, prompt, raw_views,
)
from inkling_duplex.reasoning_gain import finite


class Session(Protocol):
    def observe(self, ids: Sequence[int], span: slice) -> tuple[np.ndarray, np.ndarray]: ...

    def argmax(self, states: np.ndarray) -> np.ndarray: ...


def user_span(request_ids, chat):
    ids = prompt(request_ids)
    before, after = tuple(chat["before"]), tuple(chat["after"])
    if not before or not after or ids[:len(before)] != before or ids[-len(after):] != after:
        raise ValueError("Changed chat envelope")
    span = slice(len(before), len(ids) - len(after))
    if span.start >= span.stop or any(i >= ORDINARY for i in ids[span]):
        raise ValueError("Expected ordinary user tokens")
    return ids, span


def simplex(value, width):
    x = finite(value, (len(value), width))
    if not len(x) or np.min(x) < 0 or np.max(np.abs(x.sum(axis=1) - 1)) > 1e-6:
        raise ValueError("Expected normalized distributions")
    return x


def softmax(x):
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Invalid logit table")
    values = np.exp(x - x.max(axis=1, keepdims=True))
    return values / values.sum(axis=1, keepdims=True)


def unit(x):
    value = x.astype(np.float32)
    scale = np.sqrt((value * value).mean(1, keepdims=True))
    if not np.isfinite(scale).all() or scale.min() <= 0:
        raise ValueError("Invalid token vector")
    return value / scale


def token_features(tokens, lengths):
    n = len(tokens)
    if (
        tokens.shape != (n, 2, WIDTH) or tokens.dtype != np.float16 or not n
        or lengths.ndim != 1 or lengths.dtype.kind not in "iu" or not len(lengths)
        or lengths.min() < 1 or lengths.max() > 224 or int(lengths.sum()) != n
    ):
        raise ValueError("Token segmentation")
    ends = np.cumsum(lengths, dtype=np.int64)
    start = ends - lengths.astype(np.int64)
    last = np.repeat(ends - 1, lengths.astype(np.int64))
    index = np.arange(n)
    h, e = unit(tokens[:, 0]), unit(tokens[:, 1])
    return (
        np.column_stack([h, h[np.minimum(index + 3, last)], h[np.minimum(index + 7, last)]]),
        np.column_stack([e, e[np.minimum(index + 1, last)]]),
        start, np.repeat(np.arange(len(start)), lengths.astype(np.int64)),
    )


def attend(logits, start, rows):
    peak = np.maximum.reduceat(logits, start, axis=0)
    values = np.exp(logits - peak[rows])
    return values / np.add.reduceat(values, start, axis=0)[rows]


def decomposed(goal, cost):
    if len(goal) != len(cost):
        raise ValueError("Unpaired marginals")
    product = (simplex(goal, 4)[:, :, None] * simplex(cost, 2)[:, None, :]).reshape(-1, 8)
    return product, np.column_stack((np.ones(len(goal)), goal, cost, product))


def read_request(tokens, lengths, reader):
    h, e, start, rows = token_features(tokens, lengths)
    logits = h @ finite(reader["pointer"], (3 * WIDTH, 2))
    attention = attend(logits, start, rows)
    values = e @ finite(reader["filler"], (2 * WIDTH, 6))
    goal = np.add.reduceat(attention[:, :1] * softmax(values[:, :4]), start, axis=0)
    cost = np.add.reduceat(attention[:, 1:] * softmax(values[:, 4:]), start, axis=0)
    marginal, features = decomposed(goal, cost)
    joint = softmax(np.log(np.maximum(marginal, 1e-12)) + features @ finite(reader["joint"], (15, 8)))
    return {"joint": joint, "decomposed": marginal}


def listen(x, y, ticks, bridge):
    raw = raw_views(x, y, ticks, bridge["factors"])["full"]
    features = block(raw, bridge["audio_stats"])
    mass = softmax(finite(y, (len(x), 8)))
    other = [i for i in range(8) if i not in GOAL_COLUMNS]
    post = np.column_stack((mass[:, GOAL_COLUMNS], mass[:, other].sum(1)))
    z = np.column_stack((np.ones(len(post)), features))
    corrected = softmax(np.log(np.maximum(post, 1e-12)) + z @ finite(bridge["listener"], (25, 5)))
    return post, corrected, features


def task_features(joint, previous, current, *, learned=False):
    n = len(joint)
    if len(previous) != n or len(current) != n:
        raise ValueError("One request per pair")
    distribution = simplex(joint, 8).reshape(n, 4, 2)
    goal, amount = distribution.sum(2), distribution.sum(1)
    a, b = simplex(previous, 5)[:, :4], simplex(current, 5)[:, :4]
    if learned:
        return np.column_stack((
            np.ones(n), (goal[:, :, None] * a[:, None, :]).reshape(n, 16),
            (goal[:, :, None] * b[:, None, :]).reshape(n, 16), amount,
        ))
    return np.column_stack((np.ones(n), (goal * a).sum(1), (goal * b).sum(1), amount @ np.array([0.2, 0.6])))


def action_state(features, bridge, *, learned=False):
    width = 35 if learned else 4
    key = "learned" if learned else "fixed"
    value = finite(features, (len(features), width))
    matrix = finite(bridge[key]["weights"], (width, WIDTH))
    state = finite(bridge["mean"], (WIDTH,)) + value @ matrix
    if not np.isfinite(state).all() or np.max(np.abs(state)) > np.finfo(np.float16).max:
        raise ValueError("Invalid decoder state")
    return state.astype(np.float16)


def choose(
    session: Session, request_ids: Sequence[int], previous: Take, current: Take, bridge: dict, *, learned: bool = False,
) -> Dispatch:
    if not isinstance(previous, Take) or not isinstance(current, Take) or type(learned) is not bool:
        raise ValueError("Expected two takes and a boolean head selector")
    ids, span = user_span(request_ids, bridge["chat"])
    letters = action_ids(bridge["tokens"])
    _, positions = session.observe(ids, span)
    request = read_request(positions, np.array([span.stop - span.start]), bridge["reader"])
    takes = (previous, current)
    _, audio, _ = listen(
        np.stack([v.vector960 for v in takes]), np.stack([v.logits8 for v in takes]),
        np.array([v.ticks for v in takes]), bridge,
    )
    features = task_features(request["joint"], audio[:1], audio[1:], learned=learned)
    token = session.argmax(action_state(features, bridge, learned=learned))
    if token.shape != (1,):
        raise ValueError("One native output required")
    action = int(commands(token, letters)[0])
    return Dispatch(int(token[0]), ACTIONS[action] if action >= 0 else None)
