from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass
from numbers import Real

import numpy as np


WORD = re.compile(r"\w+(?:['’]\w+)*|[^\w\s]")
SPECIAL = ("end", "copy", "space", "initial", "space_initial")
CAP = 48
EOS = 0
START = (-1, -1)


@dataclass(frozen=True, slots=True)
class State:
    common: frozenset[str]
    features: dict[str, int]
    tags: np.ndarray
    vocabulary: tuple[str, ...]
    contexts: dict[str, int]
    weights: np.ndarray


@dataclass(frozen=True, slots=True)
class Reply:
    text: str
    stopped: bool
    selected: tuple[int, ...]
    operations: tuple[int, ...]
    sources: tuple[int, ...]
    timings_ns: tuple[int, int, int]


def validate(state):
    if (
        not isinstance(state.common, frozenset)
        or not all(type(word) is str and word and not any(ch.isdigit() for ch in word) for word in state.common)
        or state.vocabulary[:len(SPECIAL)] != SPECIAL
        or len(set(state.vocabulary)) != len(state.vocabulary) or len(state.vocabulary) <= len(SPECIAL)
        or any(
            not op.startswith("=") or not WORD.fullmatch(op[1:].lstrip(" "))
            or op.startswith("=  ") or any(ch.isdigit() for ch in op)
            for op in state.vocabulary[len(SPECIAL):]
        )
    ):
        raise ValueError("Invalid emission vocabulary")
    for index in (state.features, state.contexts):
        if not index or not all(
            type(k) is str and k and type(v) is int and v == i for i, (k, v) in enumerate(index.items())
        ):
            raise ValueError("Noncanonical feature index")
    for values, shape in (
        (state.tags, (len(state.features) + 1,)),
        (state.weights, (len(state.contexts) * 2, len(state.vocabulary))),
    ):
        if type(values) is not np.ndarray or values.dtype != np.float64 or values.shape != shape or not np.isfinite(values).all():
            raise ValueError("Invalid copy model weights")


def arrays(state):
    validate(state)
    spec = [sorted(state.common), list(state.features), list(state.vocabulary), list(state.contexts)]
    metadata = json.dumps(spec, ensure_ascii=True, separators=(",", ":")).encode()
    return {"tags": state.tags, "weights": state.weights, "grammar": np.frombuffer(metadata, np.uint8)}


def index(values):
    return {key: i for i, key in enumerate(values)}


def restore(items):
    if set(items) != {"grammar", "tags", "weights"}:
        raise ValueError("Wrong model fields")
    metadata = items["grammar"]
    if metadata.ndim != 1 or metadata.dtype != np.uint8 or not 0 < metadata.size <= 2 ** 22:
        raise ValueError("Invalid generator metadata")
    common, features, vocabulary, contexts = json.loads(metadata.tobytes())
    state = State(frozenset(common), index(features), items["tags"], tuple(vocabulary), index(contexts), items["weights"])
    if not np.array_equal(arrays(state)["grammar"], metadata):
        raise ValueError("Noncanonical generator metadata")
    return state


def tokens(turns):
    if (
        type(turns) not in (tuple, list) or not turns
        or any(type(turn) is not str or not turn.strip() for turn in turns)
        or sum(map(len, turns)) > 4096
    ):
        raise ValueError("Expected nonempty prior user turns")
    return tuple(w for turn in turns for w in WORD.findall(turn))


def _shape(word):
    if any(c.isdigit() for c in word):
        return "<num>"
    return "<word>" if word[0].isalpha() else "<symbol>"


def _distance(shapes):
    distance = 9
    for shape in shapes:
        distance = 0 if shape == "<num>" else min(distance + 1, 9)
        yield distance


def evidence_features(words, common):
    shape = tuple(_shape(w) for w in words)
    keys = tuple(w.casefold() if w.casefold() in common else s for w, s in zip(words, shape, strict=True))
    bag = tuple(sorted(set(keys)))
    doc = tuple("doc:" + item for item in bag)
    ranks = 0
    left = tuple(_distance(shape))
    right = tuple(_distance(reversed(shape)))[::-1]
    padded = ("<edge>", "<edge>", *keys, "<edge>", "<edge>")
    types = ("<edge>", "<edge>", *shape, "<edge>", "<edge>")
    for i, kind in enumerate(shape):
        features = [
            "bias", *doc, f"L{left[i]}", f"R{right[i]}",
            f"pre:{padded[i+1]}:{keys[i]}", f"post:{keys[i]}:{padded[i+3]}",
            f"near:{kind}:{left[i]}:{right[i]}",
        ]
        for j in range(5):
            features.extend((f"w{j}:{padded[i+j]}", f"s{j}:{types[i+j]}"))
        if kind == "<num>":
            ranks += 1
            features.extend(f"number{ranks}:{x}" for x in bag)
        yield features


def viterbi(scores, transition):
    off, on = 0.0, -math.inf
    back = []
    for score in scores:
        back.append((on > off, on + transition > off))
        off, on = max(off, on), score + max(off, on + transition)
    active = on > off
    indices = []
    for i in reversed(range(len(back))):
        if active:
            indices.append(i)
        active = back[i][int(active)]
    return tuple(reversed(indices))


def select(state, words):
    scores = (
        sum(float(state.tags[state.features[f]]) for f in row if f in state.features)
        for row in evidence_features(words, state.common)
    )
    return viterbi(scores, float(state.tags[-1]))


def progress(cursor, total):
    if total == 0:
        return "empty"
    if cursor == 0:
        return "ready"
    return "inside" if cursor < total else "spent"


def context(history, phase):
    a, b = history
    return ("bias", phase, f"p{b}", f"p{a}/{b}", f"{phase}:{b}", f"{phase}:{a}/{b}")


def copied(op, source):
    if not 0 < op < len(SPECIAL):
        raise ValueError("Expected a pointer operation")
    value = source[:1].upper() + source[1:] if op in (3, 4) else source
    return (" " if op in (2, 4) else "") + value


def emit(vocabulary, op, words, selected, cursor):
    if not 0 <= op < len(vocabulary):
        raise ValueError("Unknown learned operation")
    if op == EOS:
        return "", -1
    if op >= len(SPECIAL):
        return vocabulary[op][1:], -1
    if cursor >= len(selected):
        raise ValueError("Read beyond evidence")
    origin = selected[cursor]
    return copied(op, words[origin]), origin


def audit(state, prior_user_turns, reply):
    words = tokens(prior_user_turns)
    ops = reply.operations
    if (
        not 1 <= len(ops) <= CAP or len(reply.sources) != len(ops)
        or any(type(k) is not int for k in (*ops, *reply.sources, *reply.selected))
        or reply.selected != tuple(sorted(set(reply.selected)))
        or any(not 0 <= k < len(words) for k in reply.selected)
        or EOS in ops[:-1] or reply.stopped is not (ops[-1] == EOS)
        or not reply.stopped and len(ops) != CAP
    ):
        raise ValueError("Invalid operation trace")
    cursor, pieces = 0, []
    for op, source in zip(ops, reply.sources, strict=True):
        piece, origin = emit(state.vocabulary, op, words, reply.selected, cursor)
        if source != origin:
            raise ValueError("Pointer and source index differ")
        cursor += int(origin >= 0)
        pieces.append(piece)
    if "".join(pieces) != reply.text:
        raise ValueError("Edited reply")
    return cursor


def strength(margin, continuous):
    if (
        isinstance(margin, (bool, np.bool_)) or not isinstance(margin, Real)
        or not math.isfinite(margin) or type(continuous) is not bool
    ):
        raise ValueError("Expected finite raw reader margin")
    if continuous:
        return math.tanh(float(margin))
    return 1.0 if margin > 0 else -1.0


def realize(state, prior_user_turns, action_margin, *, continuous=False, copy=True):
    start = time.perf_counter_ns()
    value = strength(action_margin, continuous)
    if type(copy) is not bool:
        raise ValueError("Invalid copy mode")
    words = tokens(prior_user_turns)
    selected = select(state, words)
    tagged = time.perf_counter_ns() - start
    cursor, history = 0, START
    operations, sources, pieces = [], [], []
    size = len(state.contexts)
    for i in range(CAP):
        phase = progress(cursor, len(selected))
        rows = [state.contexts[k] for k in context(history, phase) if k in state.contexts]
        logits = state.weights[rows].sum(0) + value * state.weights[[r + size for r in rows]].sum(0)
        if cursor >= len(selected) or not copy:
            logits[1:len(SPECIAL)] = -np.inf
        op = int(np.argmax(logits))
        text, source = emit(state.vocabulary, op, words, selected, cursor)
        operations.append(op)
        sources.append(source)
        pieces.append(text)
        if i == 0:
            first = time.perf_counter_ns() - start
        if op == EOS:
            break
        cursor += int(source >= 0)
        history = history[1], op
    text = "".join(pieces)
    elapsed = time.perf_counter_ns() - start
    return Reply(text, operations[-1] == EOS, selected, tuple(operations), tuple(sources), (tagged, first, elapsed))
