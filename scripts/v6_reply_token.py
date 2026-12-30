from __future__ import annotations

import hashlib
import io
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from types import MappingProxyType

import numpy as np


ARMS = ("full", "soft", "hard", "p40", "donor", "text")
AXES = (slice(0, 5), slice(5, 8), slice(8, 11))
MAP = (0, 1, 2, 0, 0)
WIDTH = 99
RAW = 8
STYLES = 11
DIM = STYLES + RAW
LIMIT = 16
VOCAB = 248320
ORDINARY = 248044
STOPS = (248046, 248044)
SUPPORT = 32
GREEDY = 64
TEACHER = 96
PROMPT = 224
LIMITS = (2048, 2048, 2048, 4096)


def check(condition, key):
    if not condition:
        raise ValueError(key)


def lexical(ids, *, empty=False):
    check(not np.ma.isMaskedArray(ids) and isinstance(ids, (list, tuple, np.ndarray)), "lexical_vector")
    array = np.asarray(ids)
    check(array.ndim == 1 and (empty or array.size), "lexical_length")
    if array.size:
        check(array.dtype.kind in "iu" and np.all((array >= 0) & (array < ORDINARY)), "lexical_id")
        check(all(not isinstance(i, (bool, np.bool_)) for i in ids), "boolean_id")
    return tuple(map(int, array))


def matrix(x, shape):
    check(isinstance(x, np.ndarray) and not np.ma.isMaskedArray(x)
          and x.dtype == np.float64 and x.shape == shape and np.isfinite(x).all(), "numeric_matrix")
    return x


def normalize(audio, center, scale):
    return np.clip((audio - center) * scale, -6, 6) / np.repeat(np.sqrt([1, 14, 84]), [1, 14, 84])


def probabilities(values):
    x = np.asarray(values, dtype=np.float64).copy()
    check(x.shape[-1] == STYLES and np.isfinite(x).all(), "axis_logits")
    for axis in AXES:
        part = x[..., axis]
        part -= part.max(axis=-1, keepdims=True)
        np.exp(part, out=part)
        part /= part.sum(axis=-1, keepdims=True)
    return x


def terms(seq, block):
    for word in seq:
        yield block, word, -1
    for left, right in pairwise(seq):
        yield block + 1, left, right


def divisor(n):
    return np.sqrt(max(1, 2 * n - 1))


@dataclass(frozen=True, slots=True)
class Acoustic:
    style: tuple[float, ...]
    residual: tuple[float, ...]

    def __post_init__(self):
        values = np.asarray(self.style)
        check(isinstance(self.style, tuple) and values.shape == (STYLES,)
              and values.dtype.kind == "f" and np.isfinite(values).all() and values.min() >= 0
              and all(abs(values[s].sum() - 1) < 1e-10 for s in AXES), "style_vector")
        check(isinstance(self.residual, tuple) and len(self.residual) == RAW
              and np.isfinite(self.residual).all() and np.max(np.abs(self.residual)) <= 4, "residual_vector")

    @property
    def categories(self):
        return tuple(int(np.argmax(self.style[s])) for s in AXES)

    @property
    def code(self):
        return MAP[self.categories[0]]


@dataclass(frozen=True, slots=True)
class Token:
    code: int | None
    style: tuple[float, ...] | None
    residual: tuple[float, ...] | None
    context: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class Adjustment:
    ids: tuple[int, ...]
    deltas: tuple[float, ...]
    base: int
    winner: int
    reason: str

    def at(self, target):
        return self.deltas[self.ids.index(target)] if target in self.ids else 0.0


def log_partition(values):
    maximum = float(np.max(values))
    return maximum + float(np.log(np.exp(values.astype(np.float64) - maximum).sum()))


def checked_logits(values):
    check(isinstance(values, np.ndarray) and not np.ma.isMaskedArray(values)
          and values.dtype.kind == "f" and values.shape == (VOCAB,) and np.isfinite(values).all(),
          "base_logits")
    return values.astype(np.float64, copy=False)


def support(values, best):
    plausible = np.flatnonzero(values[:ORDINARY] >= values[best] - 2.0)
    return plausible[np.argsort(-values[plausible], kind="stable")[:SUPPORT]]


def shift(values, best, ids, scores):
    base = values[ids]
    increments = np.clip(scores[1:] - scores[0], -1.0, 1.0)
    check(np.isfinite(increments).all() and increments.shape == base.shape, "shift_geometry")
    if np.all(increments == increments[0]):
        return Adjustment((), (), best, best, "constant")
    moved = base + increments
    diff = increments + (log_partition(base) - log_partition(moved))
    final = base + diff
    maximum = final.max()
    proposed = int(ids[final == maximum].min())
    rivals = np.flatnonzero(values >= maximum)
    if not np.isin(rivals, ids).all():
        return Adjustment((), (), best, best, "outside")
    check(abs(log_partition(final) - log_partition(base)) < 1e-9, "mass_preservation")
    return Adjustment(tuple(map(int, ids)), tuple(map(float, diff)), best, proposed, "adjusted")


def immutable(x):
    return np.frombuffer(x.tobytes(), dtype=x.dtype).reshape(x.shape)


class Head:
    def __init__(self, arrays: Mapping[str, np.ndarray]):
        check(set(arrays) == {"center", "scale", "acoustic", "regression", "basis",
                              "prior", "dictionary", "critic"}, "state_fields")
        dictionary = arrays["dictionary"]
        check(isinstance(dictionary, np.ndarray) and not np.ma.isMaskedArray(dictionary)
              and dictionary.dtype == np.int64 and dictionary.ndim == 2 and dictionary.shape[1] == 3
              and 0 < len(dictionary) <= sum(LIMITS), "dictionary_shape")
        entries = [tuple(map(int, row)) for row in dictionary]
        check(len(entries) == len(set(entries)) and all(
            0 <= b < 4 and 0 <= a < ORDINARY and
            (c == -1 if not b % 2 else 0 <= c < ORDINARY) for b, a, c in entries
        ) and all(np.count_nonzero(dictionary[:, 0] == i) <= lim for i, lim in enumerate(LIMITS)),
            "dictionary_entry")
        self.lookup = MappingProxyType({k: i + 1 for i, k in enumerate(entries)})
        for name, shape in {
            "center": (WIDTH,), "scale": (WIDTH,), "acoustic": (WIDTH + 1, STYLES),
            "regression": (STYLES + 1, WIDTH), "basis": (WIDTH, RAW), "prior": (STYLES,),
            "critic": (len(entries) + 1, DIM),
        }.items():
            setattr(self, name, immutable(matrix(arrays[name], shape)))
        check((self.scale >= 0).all() and (self.prior > 0).all()
              and all(abs(self.prior[s].sum() - 1) < 1e-10 for s in AXES), "state_probability")
        self.zero = immutable(np.zeros(DIM))

    def listen(self, features99):
        x = normalize(matrix(features99, (WIDTH,)), self.center, self.scale)
        style = probabilities(x @ self.acoustic[1:] + self.acoustic[0])
        residual = (x - self.regression[0] - style @ self.regression[1:]) @ self.basis
        return Acoustic(tuple(map(float, style)), tuple(map(float, np.clip(residual, -4, 4))))

    def _sum(self, seq, block):
        indexes = [self.lookup[k] for k in terms(seq, block) if k in self.lookup]
        return self.critic[indexes].sum(axis=0) if indexes else self.zero

    def prepare(self, features99, context_ids, *, arm="full", donor=None):
        check(arm in ARMS and (arm == "donor") == (donor is not None), "conditioning_arm")
        if arm == "text":
            check(features99 is None, "text_input")
            return Token(None, None, None, ())
        heard = self.listen(features99)
        if arm == "p40":
            return Token(heard.code, None, None, ())
        if donor is not None:
            replacement = self.listen(donor)
            check(heard.categories[0] == replacement.categories[0], "donor_emotion")
            heard = replacement
        context = lexical(context_ids)
        base = self.critic[0] + self._sum(context, 0) / divisor(len(context))
        style = heard.style
        if arm == "hard":
            style = tuple(float(k == c) for s, c in zip(AXES, heard.categories, strict=True)
                          for k in range(s.stop - s.start))
        raw = heard.residual if arm in ("full", "donor") else None
        return Token(heard.code, style, raw, tuple(map(float, base)))

    def _evidence(self, token, rows):
        p = probabilities(rows[:, :STYLES])
        ratio = p * (np.asarray(token.style) / self.prior)
        score = sum(np.log(np.maximum(ratio[:, s].sum(axis=1), 1e-300)) for s in AXES)
        if token.residual is not None:
            score -= 0.5 * np.square(rows[:, STYLES:] - token.residual).mean(axis=1)
        check(np.isfinite(score).all(), "energy_range")
        return score

    def evidence(self, token, prefix_ids):
        prefix = lexical(prefix_ids, empty=True)
        check(token.style is not None and len(prefix) <= LIMIT, "prefix_evidence")
        row = np.asarray(token.context) + self._sum(prefix, 2) / divisor(len(prefix))
        return float(self._evidence(token, row[None])[0])

    def _alternatives(self, token, prefix, ids):
        rows = np.empty((len(ids) + 1, DIM), np.float64)
        total = self._sum(prefix, 2)
        rows[0] = total / divisor(len(prefix))
        for i, target in enumerate(ids, start=1):
            rows[i] = total
            u = self.lookup.get((2, target, -1))
            if u:
                rows[i] += self.critic[u]
            if prefix:
                b = self.lookup.get((3, prefix[-1], target))
                if b:
                    rows[i] += self.critic[b]
        rows[1:] /= divisor(len(prefix) + 1)
        return self._evidence(token, rows + token.context)

    def adjust(self, token, prefix_ids, base_logits):
        values = checked_logits(base_logits)
        best = int(np.argmax(values))
        if token is None or token.style is None:
            return Adjustment((), (), best, best, "disabled")
        if len(prefix_ids) >= LIMIT:
            return Adjustment((), (), best, best, "late")
        if best >= ORDINARY:
            return Adjustment((), (), best, best, "reserved")
        prefix = lexical(prefix_ids, empty=True)
        ids = support(values, best)
        scores = self._alternatives(token, prefix, ids)
        return shift(values, best, ids, scores)


def load(path, sha256):
    path = Path(path).absolute()
    check(path.resolve(strict=True) == path and path.is_file() and path.stat().st_size <= 8 * 2**20,
          "head_file")
    raw = path.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == sha256, "head_identity")
    with np.load(io.BytesIO(raw), allow_pickle=False) as bank:
        check(len(set(bank.files)) == len(bank.files), "duplicate_array")
        return Head({k: bank[k] for k in bank.files if k != "binding"})
