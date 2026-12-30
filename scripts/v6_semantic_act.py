from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter, defaultdict

import numpy as np

from scripts import v6_conditioned_act as p60
from scripts.v6_semantic_act_encoder import Encoder, default_encoder


ROLES = ("system", "user", "assistant", "user")
ARMS = ("semantic", "original_only", "additive", "lexical", "p60")
WIDTH = 18
RIDGE = 0.01
TEMPERATURE = 0.125
BOUNDARIES = re.compile(r"[.!?;\r\n。！？；]+")
WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)*")


def _normalized(text):
    return unicodedata.normalize("NFKC", text).replace("’", "'").replace("‘", "'")


def _local(words, query):
    folded = tuple(word.casefold() for word in words)
    result = []
    cursor = 0
    matched = False
    while cursor < len(words):
        if folded[cursor:cursor + len(query)] == query:
            result.append("it")
            cursor += len(query)
            matched = True
        else:
            result.append(words[cursor])
            cursor += 1
    if matched:
        return " ".join(result) + "."


def views(messages):
    if (
        not isinstance(messages, (tuple, list)) or len(messages) != 4
        or any(
            not isinstance(message, (tuple, list)) or len(message) != 2 or message[0] != role
            or not isinstance(message[1], str) or not message[1].strip() or "\0" in message[1]
            for role, message in zip(ROLES, messages, strict=True)
        )
    ):
        raise ValueError("Expected one four-message dialogue with ordered role and text pairs")
    query = tuple(word.casefold() for word in WORD.findall(_normalized(messages[-1][1])))
    if not query:
        raise ValueError("Expected a nonempty user query")
    history, local = [], []
    for unit in BOUNDARIES.split(_normalized(messages[1][1])):
        if words := WORD.findall(unit):
            history.append(" ".join(words) + ".")
            if focused := _local(words, query):
                local.append(focused)
    if not history:
        raise ValueError("Expected a prior user request")
    return query, (tuple(history), tuple(local))


def references(examples):
    documents = defaultdict(list)
    for messages in examples:
        query, units = views(messages)
        documents[query].append(units)
    if len(documents) < 2:
        raise ValueError("Training references need independent queries")
    banks = []
    for k in range(2):
        varied = []
        for group in documents.values():
            items = [set(row[k]) for row in group]
            varied.append(set.union(*items) - set.intersection(*items))
        bank = tuple(sorted(set.intersection(*varied)))
        if len(bank) != 3:
            raise ValueError("Expected three independently varying references in each view")
        banks.append(bank)
    return tuple(banks)


def pack_banks(banks):
    return np.frombuffer(json.dumps(banks, separators=(",", ":")).encode(), np.uint8)


def unpack_banks(values):
    if values.ndim != 1 or values.dtype != np.uint8 or not 0 < values.size <= 8192:
        raise ValueError("Malformed training reference encoding")
    banks = tuple(tuple(bank) for bank in json.loads(values.tobytes()))
    if len(banks) != 2 or any(
        len(bank) != 3 or tuple(sorted(set(bank))) != bank or any(type(x) is not str or not x for x in bank)
        for bank in banks
    ):
        raise ValueError("Malformed training references")
    return banks


def _grams(text):
    words = tuple(word.casefold() for word in WORD.findall(text))
    chars = " ".join(words)
    return Counter(words), Counter(zip(words, words[1:])), Counter(zip(chars, chars[1:], chars[2:]))


def _dice(left, right):
    size = left.total() + right.total()
    return 2.0 * (left & right).total() / size if size else 0.0


def lexical(unit, bank):
    source = _grams(unit)
    return np.asarray([
        [_dice(a, b) for a, b in zip(source, _grams(reference), strict=True)]
        for reference in bank
    ], np.float64)


def pooled(units, bank, encoder):
    if not units:
        return np.zeros(WIDTH, np.float64)
    responses = np.asarray([encoder(unit, bank) for unit in units], np.float64)
    if responses.shape != (len(units), 3, 3) or not np.isfinite(responses).all() or (abs(responses) > 1).any():
        raise ValueError("Expected bounded NLI or lexical features")
    return np.concatenate((responses.mean(axis=0).ravel(), responses.max(axis=0).ravel()))


def features(parts, banks, encoder):
    return np.stack([pooled(units, bank, encoder) for units, bank in zip(parts, banks, strict=True)])


def matrix(x, product):
    history, local = x[:, 0], x[:, 1]
    columns = [np.ones(len(x), np.float64), history, local]
    if product:
        columns.append((history[:, :, None] * local[:, None, :]).reshape(len(x), -1))
    return np.column_stack(columns)


def fit_head(pooled_inputs, targets, mass, *, product=True):
    n = len(pooled_inputs)
    if (
        not n or pooled_inputs.shape != (n, 2, WIDTH) or not np.isfinite(pooled_inputs).all()
        or targets.shape != (n, 3) or targets.dtype.kind not in "iu" or (targets < 0).any() or (targets > 3).any()
        or mass.shape != (n,) or not np.isfinite(mass).all() or (mass <= 0).any()
    ):
        raise ValueError("Invalid P70 training inputs")
    mean = np.average(pooled_inputs, axis=0, weights=mass)
    variance = np.average((pooled_inputs - mean) ** 2, axis=0, weights=mass)
    scale = np.sqrt(WIDTH) * np.maximum(np.sqrt(variance), 0.025)
    x = matrix((pooled_inputs - mean) / scale, product)
    y = np.eye(4)[targets].reshape(n, 12)
    root = np.sqrt(mass)[:, None]
    x *= root
    gram = x.T @ x
    weight = np.linalg.solve(gram + RIDGE * np.eye(len(gram)), x.T @ (y * root))
    if not np.isfinite(weight).all():
        raise ValueError("Nonfinite semantic reader")
    return {"mean": mean, "scale": scale, "weight": weight}


def apply_head(state, x, *, product=True):
    design = matrix((x - state["mean"]) / state["scale"], product)
    scores = (design @ state["weight"]).reshape(len(x), 3, 4)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite action scores")
    p = np.exp((scores - scores.max(axis=-1, keepdims=True)) / TEMPERATURE)
    return p / p.sum(axis=-1, keepdims=True)


def head(state, arm):
    return {k.removeprefix(arm + "."): v for k, v in state.items() if k.startswith(arm + ".")}


def predict(state, messages, encoder=None):
    _, parts = views(messages)
    banks = unpack_banks(state["references"])
    x = features(parts, banks, default_encoder() if encoder is None else encoder)
    return apply_head(head(state, "semantic"), x[None])[0]


def predict_all(state, messages, encoder=None):
    _, parts = views(messages)
    banks = unpack_banks(state["references"])
    semantic = features(parts, banks, default_encoder() if encoder is None else encoder)
    lexical_x = features(parts, banks, lexical)
    result = {}
    for name in ARMS[:-1]:
        x = lexical_x if name == "lexical" else semantic
        result[name] = apply_head(head(state, name), x[None], product=name != "additive")[0]
    result["p60"] = p60.predict(head(state, "p60"), [messages])["product"][0]
    return result
