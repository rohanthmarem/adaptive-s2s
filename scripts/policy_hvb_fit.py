from __future__ import annotations

import math
import re
import unicodedata
from array import array
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy import linalg, sparse
from scipy.special import expit

from scripts import policy_hvb_data as data


ARMS = tuple(data.PLAN["fit"]["arms"])
TRAINED = tuple(name for name in ARMS if name not in ("prior", "swap", "shuffled"))
TOLERANCE = data.PLAN["score"]["match_max_ms"]


@dataclass(frozen=True)
class Query:
    token: str
    issue: str
    caller: str
    agent: str
    source: str
    current: str
    previous: str
    history: tuple[tuple[str, str], ...]
    duration: int
    gap: int
    elapsed: int
    count: int
    previous_ms: int
    previous_gap: int
    recent_ms: int


def normalized(value):
    text = unicodedata.normalize("NFKC", value).casefold().replace("’", "'")
    return " ".join(text.split())


def words(value):
    return tuple(re.findall(r"[^\W_]+(?:'[^\W_]+)*", normalized(value)))


def match(items):
    groups = defaultdict(list)
    for i, item in enumerate(items):
        exact = words(item.current)
        if exact:
            groups[item.caller, exact].append(i)
    chosen, pairs = set(), []
    for group in groups.values():
        candidates = []
        for i, j in combinations(group, 2):
            a, b = items[i], items[j]
            gap = abs(a.duration - b.duration)
            if gap <= TOLERANCE and a.issue != b.issue:
                candidates.append((gap, *sorted((a.token, b.token)), i, j))
        for _, _, _, i, j in sorted(candidates):
            if i not in chosen and j not in chosen:
                chosen.update((i, j))
                pairs.append((i, j))
    return sorted(pairs)


def permutation(items):
    counts = Counter(q.issue for q in items)
    n = len(items)
    offset = max(counts.values(), default=0)
    if not n or 2 * offset > n:
        raise ValueError("No cross-call permutation")
    order = sorted(range(n), key=lambda i: (data.key(["control", items[i].issue]), items[i].token))
    result = [None] * n
    for i, j in zip(order, order[offset:] + order[:offset], strict=True):
        if items[i].issue == items[j].issue:
            raise ValueError("Same-issue control")
        result[i] = j
    return result


def grams(value, characters):
    sequence = normalized(value) if characters else words(value)
    sizes = (3, 4, 5) if characters else (1, 2, 3)
    return {sequence[i:i + n] for n in sizes for i in range(len(sequence) - n + 1)}


def incidence(rows, vocabulary, characters, learn, check):
    columns, offsets = array("i"), array("i", [0])
    for i, text in enumerate(rows):
        if i % 32 == 0:
            check()
        for g in sorted(grams(text, characters)):
            index = vocabulary.setdefault(g, len(vocabulary)) if learn else vocabulary.get(g)
            if index is not None:
                columns.append(index)
        offsets.append(len(columns))
    mat = sparse.csr_matrix(
        (np.ones(len(columns)), np.asarray(columns), np.asarray(offsets)), shape=(len(rows), len(vocabulary)),
    )
    mat.sort_indices()
    return mat


def embed(matrix, idf):
    x = matrix.multiply(idf).tocsr()
    norm = np.sqrt(x.multiply(x).sum(axis=1).A1)
    return x.multiply((1.0 / np.maximum(norm, 1e-12))[:, None]).tocsr()


def lexical(train, target, check=lambda: None):
    total = np.zeros((len(target), len(train)), dtype=np.float64)
    for characters in (False, True):
        vocab = {}
        left = incidence(train, vocab, characters, True, check)
        if not vocab:
            continue
        idf = np.log((1 + len(train)) / (1 + np.bincount(left.indices, minlength=len(vocab)))) + 1
        refs = embed(left, idf)
        actual = refs if train is target else embed(incidence(target, vocab, characters, False, check), idf)
        check()
        total += (actual @ refs.T).toarray() * 0.5
    return total


def dense(train, target):
    x = np.asarray(train, dtype=np.float64)
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-8] = 1

    def standard(values):
        z = np.clip((np.asarray(values, dtype=np.float64) - mean) / scale, -5, 5)
        return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)

    refs = standard(x)
    actual = refs if target is train else standard(target)
    linear = actual @ refs.T
    return 0.5 * (linear + linear * linear)


def timing(item, history):
    plain = normalized(item.current)
    now = words(plain)
    clock = item.duration / 1000
    base = [clock, math.log1p(clock), len(plain), len(now), len(set(now)), len(plain) / clock, len(now) / clock]
    if not history:
        return base
    prev = words(item.previous)
    previous_terms = {word for _, text in item.history for word in words(text)}
    return base + [
        item.elapsed, item.count, item.elapsed / item.count, item.gap, item.previous_gap,
        item.previous_ms, item.recent_ms, math.log1p(item.previous_gap), math.log1p(item.gap),
        int(item.history[-1][0] == "caller"), sum(r == "caller" for r, _ in item.history),
        len(prev), 1000 * len(prev) / item.previous_ms, len(set(now) & set(prev)),
        len(set(now) & previous_terms), len(set(now) & set(prev)) / max(1, len(set(now) | set(prev))),
        int(now == prev), sum(len(words(t)) for _, t in item.history),
    ]


def role_text(item):
    return " ".join(f"{role} {value}" for role, value in item.history)


def kernels(train, x, target, y, check):
    def text(view):
        left = [view(q) for q in train]
        right = left if train is target else [view(q) for q in target]
        result = lexical(left, right, check)
        check()
        return result

    def clocks(history):
        left = [timing(q, history) for q in train]
        right = left if train is target else [timing(q, history) for q in target]
        return dense(left, right)

    def acoustic(name, start, stop):
        left = x[name][:, start:stop]
        right = left if x is y else y[name][:, start:stop]
        result = dense(left, right)
        check()
        return result

    c = text(lambda q: q.current)
    yield "current", c
    h = 0.5 * (text(lambda q: q.previous) + text(role_text))
    yield "history_only", h
    baseline = c + h + c * h
    yield "lexical", baseline
    baseline = baseline + clocks(True)
    yield "timed", baseline
    p = acoustic("small", 0, 20)
    baseline = baseline + p
    yield "prosody", baseline
    interaction = 0.5 * (1 + c + h)
    yield "small", baseline + interaction * acoustic("small", 20, 660)
    yield "early", baseline + interaction * acoustic("large", 0, 2048)
    a = np.zeros_like(c)
    for tap in range(1, 4):
        a += acoustic("large", tap * 2048, (tap + 1) * 2048) / 3
    yield "large_only", a
    yield "without_history", c + clocks(False) + p + 0.5 * (1 + c) * a
    yield "full", baseline + interaction * a
    if target is not train:
        swap = np.arange(len(target))
        for i, j in match(target):
            swap[i], swap[j] = j, i
        yield "swap", baseline + interaction * a[swap]
        yield "shuffled", baseline + interaction * a[permutation(target)]


def issue_weights(items):
    counts = Counter(q.issue for q in items)
    return np.array([len(items) / len(counts) / counts[q.issue] for q in items], dtype=np.float64)


def solve(kernel, y, weights, check):
    n = len(y)
    alpha = np.zeros(n, dtype=np.float64)
    prevalence = np.average(y, weights=weights)
    if not 0 < prevalence < 1:
        raise ValueError("Missing class")
    intercept = math.log(prevalence / (1 - prevalence))
    eta = np.full(n, intercept, dtype=np.float64)

    def objective(a, b, logits):
        return weights @ (np.logaddexp(0, logits) - y * logits) + 0.5 * (a @ (logits - b))

    for iteration in range(12):
        check()
        p = expit(eta)
        d = np.sqrt(weights * np.maximum(p * (1 - p), 1e-12))
        working = d * eta + weights * (y - p) / d
        hessian = d[:, None] * kernel * d[None, :]
        hessian.flat[::n + 1] += 1
        solution = linalg.solve(hessian, np.column_stack([working, d]), assume_a="pos", overwrite_a=True)
        proposed_b = float((d @ solution[:, 0]) / (d @ solution[:, 1]))
        proposed_a = d * (solution[:, 0] - proposed_b * solution[:, 1])
        proposed_eta = kernel @ proposed_a + proposed_b
        loss = objective(alpha, intercept, eta)
        for step in range(25):
            fraction = 2.0 ** (-step)
            a = alpha + fraction * (proposed_a - alpha)
            b = intercept + fraction * (proposed_b - intercept)
            logits = eta + fraction * (proposed_eta - eta)
            if objective(a, b, logits) <= loss + 1e-12 * (1 + abs(loss)):
                break
        else:
            raise ValueError("Unstable solver")
        alpha, intercept, eta = a, b, logits
        residual = weights * (expit(eta) - y)
        error = max(abs(residual.sum()), np.max(np.abs(alpha + residual)))
        if error < 1e-10:
            break
    if not math.isfinite(error) or error > 1e-6:
        raise ValueError("Unconverged solver")
    return {"alpha": alpha.tolist(), "bias": intercept, "iterations": iteration + 1, "residual": float(error)}


def response(kernel, model):
    return expit(kernel @ np.asarray(model["alpha"], dtype=np.float64) + model["bias"])


def check_views(items, bank):
    if not items or len({q.token for q in items}) != len(items):
        raise ValueError("Empty or duplicate query")
    if set(bank) != {"small", "large"}:
        raise ValueError("Unpaired views")
    for view, width in (("small", 660), ("large", 8192)):
        matrix = bank[view]
        if (matrix.shape != (len(items), width) or matrix.dtype != np.dtype("<f4")
                or not np.isfinite(matrix).all()):
            raise ValueError("Invalid acoustic matrix")


def subset(items, bank, selected):
    if not selected or selected != sorted(set(selected)) or min(selected) < 0 or max(selected) >= len(items):
        raise ValueError("Invalid training support")
    return [items[i] for i in selected], {k: x[selected] for k, x in bank.items()}


def train(items, bank, truth, check):
    check_views(items, bank)
    if len(truth) != len(items) or any(x is not None and x not in (0, 1) for x in truth):
        raise ValueError("Invalid outcomes")
    selected = [i for i, x in enumerate(truth) if x is not None]
    refs, x = subset(items, bank, selected)
    y = np.asarray([truth[i] for i in selected], dtype=np.float64)
    weights = issue_weights(refs)
    models = {arm: solve(matrix, y, weights, check) for arm, matrix in kernels(refs, x, refs, x, check)}
    if set(models) != set(TRAINED):
        raise ValueError("Incomplete arm coverage")
    return {
        "selected": selected, "prior": float(np.average(y, weights=weights)),
        "models": models, "tokens_sha256": data.key([q.token for q in items]),
    }


def forecast(train_items, train_bank, items, bank, fitted, check):
    check_views(train_items, train_bank)
    check_views(items, bank)
    if fitted["tokens_sha256"] != data.key([q.token for q in train_items]):
        raise ValueError("Reordered training inputs")
    if {a for q in train_items for a in (q.caller, q.agent)} & {a for q in items for a in (q.caller, q.agent)}:
        raise ValueError("Person crosses roles or partitions")
    if {q.issue for q in train_items} & {q.issue for q in items}:
        raise ValueError("Issue overlap")
    refs, x = subset(train_items, train_bank, fitted["selected"])
    arms = {"prior": [fitted["prior"]] * len(items)}
    for arm, matrix in kernels(refs, x, items, bank, check):
        name = "full" if arm in ("shuffled", "swap") else arm
        arms[arm] = response(matrix, fitted["models"][name]).tolist()
    if set(arms) != set(ARMS) or any(not 0 <= p <= 1 for values in arms.values() for p in values):
        raise ValueError("Invalid forecast")
    return {
        "tokens_sha256": data.key([q.token for q in items]), "arms": arms,
        "pairs": [list(pair) for pair in match(items)], "permutation": permutation(items),
    }
