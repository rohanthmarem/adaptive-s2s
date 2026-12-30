from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np

from scripts import v6_contrast_choice as policy
from scripts import v6_copy_reply as surface
from scripts import v6_local_choice as local
from scripts.v6_span_reply_lattice import LIMIT, segments


STUDY = "P84"
SHAPE = (12, 8, 2, 2, 4)
AVAILABILITY = ("both", "fact", "rule", "neither")
COUNT = 1536
WIDTH = 192
MAX_PATH = 2 * LIMIT
MAX_PIECES = 256
FEATURES = 386
HEADS = ("shared", "no_added", "shuffled_labels")
SYSTEMS = (*HEADS, "no_request", "forced_choice")
SIGNS = (-1, 1, 0)
DIGITS = re.compile(r"\d+")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def masked(word):
    return DIGITS.sub("0", word).casefold()


@dataclass(frozen=True, slots=True)
class Input:
    history: str
    request: str = ""

    def __post_init__(self):
        if (
            type(self.history) is not str or type(self.request) is not str or not self.history.strip()
            or local.TAG.search(self.history) or local.TAG.search(self.request)
            or max(len(self.history), len(self.request)) > 4096
        ):
            raise ValueError("Expected untagged user history and an optional request")

    def encoded(self):
        return canonical({"history": self.history, "request": self.request})

    def messages(self):
        return (("user", self.history), ("user", self.request))

    @classmethod
    def from_messages(cls, prompt):
        history, request = local.parse(prompt)
        turns = [text for role, text in prompt if role == "user"]
        item = cls(". ".join(turns[:-1]), turns[-1])
        if not request or not history or local.parse(item.messages()) != (history, request):
            raise ValueError("History normalization changed the public request")
        return item


@dataclass(frozen=True, slots=True)
class View:
    words: tuple[str, ...]
    request: tuple[str, ...]
    sentence: tuple[int, ...]

    @property
    def size(self):
        return max(self.sentence) + 1

    def signature(self):
        return digest(canonical((self.words, self.request, self.sentence)))


def view(item):
    tokens = tuple(surface.WORD.finditer(item.history))
    if not 0 < len(tokens) <= WIDTH:
        raise ValueError("History exceeds the frozen word budget")
    units = []
    owners = [-1] * len(tokens)
    left = cursor = 0
    for split in (*local.BREAK.finditer(item.history), None):
        right = split.start() if split else len(item.history)
        sentence = local.words(item.history[left:right])
        while cursor < len(tokens) and tokens[cursor].start() < right:
            if sentence and tokens[cursor].start() >= left:
                owners[cursor] = len(units)
            cursor += 1
        if sentence:
            units.append(sentence)
        left = split.end() if split else right
    if not units or tuple(units) != local.parse(item.messages())[0] or set(range(len(units))) - set(owners):
        raise ValueError("Inconsistent P58 sentence boundaries")
    return View(
        tuple(masked(t[0]) for t in tokens),
        tuple(masked(w) for w in surface.WORD.findall(item.request)),
        tuple(owners),
    )


def public(raw):
    if not isinstance(raw, bytes) or not raw.endswith(b"\n") or len(raw) > COUNT * 8192:
        raise ValueError("Noncanonical public file")
    rows, refs = [], []
    for line in raw.splitlines(keepends=True):
        row = json.loads(line)
        if (
            not isinstance(row, dict) or set(row) != {"history", "request"} or canonical(row) != line
            or any(
                type(s) is not str or not s or not s.isascii() or not s.isprintable() or s != " ".join(s.split())
                for s in row.values()
            )
        ):
            raise ValueError("Unexpected visible field or noncanonical dialogue")
        item = Input(**row)
        if not view(item).request or not local.words(item.request):
            raise ValueError("Missing request")
        rows.append(item)
        refs.append(digest(line))
    if len(rows) != COUNT or sorted(set(refs)) != refs:
        raise ValueError("Expected all unique requests in public hash order")
    return tuple(rows)


@dataclass(frozen=True, slots=True)
class Decision:
    path: tuple[int, ...]
    index: int
    fact_margin: float
    rule_margin: float
    auxiliary: tuple[float, float]

    def check(self, layout):
        if (
            any(type(n) is not int for n in self.path) or type(self.index) is not int
            or not -1 <= self.index < layout.size or len(self.auxiliary) != 2
            or not np.isfinite((self.fact_margin, self.rule_margin, *self.auxiliary)).all()
        ):
            raise ValueError("Invalid evidence decision")
        segments(self.path, len(layout.words))
        return self


def resolve(state, history, request="", *, encoder):
    from scripts.v6_grounded_step_fit import infer

    layout = view(Input(history, request))
    return infer(state, layout, encoder(layout))[0]


def candidates(base, item, rows):
    sentences, request = local.parse(item.messages())
    if not sentences or not request:
        raise ValueError("Policy binding requires a current request")
    design, _, _ = policy.encode(base, sentences, request, rows)
    return np.stack([local._routed(design.evidence, base, j, 0) for j in range(len(sentences))])


def endpoints(decision, options):
    if not -1 <= decision.index < len(options) or options.shape[1:] != (2,) or not np.isfinite(options).all():
        raise ValueError("Incomplete action endpoints")
    return np.zeros(2) if decision.index < 0 else options[decision.index].copy()


def render(decoder, history, path, sign, *, start=None):
    if type(sign) is not int or sign not in SIGNS:
        raise ValueError("Expected direct, permission or no action")
    if start is None:
        start = perf_counter_ns()
    words = surface.tokens((history,))
    segments(path, len(words))
    value = surface.strength(sign, sign == 0)
    cursor, previous = 0, surface.START
    size = len(decoder.contexts)
    pieces, ops, sources = [], [], []
    tagged = perf_counter_ns() - start
    for i in range(surface.CAP):
        phase = surface.progress(cursor, len(path))
        rows = [decoder.contexts[k] for k in surface.context(previous, phase) if k in decoder.contexts]
        logits = decoder.weights[rows].sum(0) + value * decoder.weights[[r + size for r in rows]].sum(0)
        if cursor >= len(path):
            logits[1:len(surface.SPECIAL)] = -np.inf
        op = int(np.argmax(logits))
        piece, origin = surface.emit(decoder.vocabulary, op, words, path, cursor)
        pieces.append(piece)
        ops.append(op)
        sources.append(origin)
        if not i:
            first = perf_counter_ns() - start
        if op == surface.EOS:
            break
        cursor += int(origin >= 0)
        previous = previous[1], op
    text = "".join(pieces)
    clocks = tagged, first, perf_counter_ns() - start
    result = surface.Reply(text, ops[-1] == surface.EOS, path, tuple(ops), tuple(sources), clocks)
    surface.audit(decoder, (history,), result)
    return result


def realize(state, history, sign, *, encoder, decoder, request=""):
    start = perf_counter_ns()
    decision = resolve(state, history, request, encoder=encoder)
    return render(decoder, history, decision.path, sign, start=start)
