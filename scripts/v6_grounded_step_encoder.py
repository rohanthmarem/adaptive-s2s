from __future__ import annotations

import hashlib
import math
import os
from collections import Counter
from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np

from scripts import v6_grounded_step as step
from scripts import v6_turn_text as original
from scripts.v6_cache import digest


MODEL = "model.onnx"
CODEC = "tokenizer.json"
STORAGE = np.dtype("<f2")
BATCH = 40
BUDGET = 1_700_000_000


def assets():
    if set(original.SPEC["files"]) != {MODEL, CODEC}:
        raise ValueError("Unexpected MiniLM files")
    for name, expected in original.SPEC["files"].items():
        path = original.BASE / name
        if path.resolve() != path.absolute() or path.is_symlink() or digest(path) != expected:
            raise ValueError("Changed MiniLM asset")


@dataclass(frozen=True, slots=True)
class Pieces:
    ids: tuple[int, ...]
    types: tuple[int, ...]
    word: tuple[int, ...]


def _locations(words):
    result = []
    for i, token in enumerate(words):
        if i:
            result.append(-1)
        result.extend([i] * len(token))
    return result


class Tokenizer:
    def __init__(self):
        import tokenizers

        assets()
        base = tokenizers.Tokenizer.from_file(str(original.BASE / CODEC))
        self.compiled = hasattr(base, "compile")
        if self.compiled:
            tokenizers.set_max_threads(1)
            base = base.compile()
        else:
            base.no_truncation()
            base.no_padding()
        self.encode = base.encode
        self.cls, self.sep, self.pad = (base.token_to_id(s) for s in ("[CLS]", "[SEP]", "[PAD]"))
        if None in (self.cls, self.sep, self.pad) or len({self.cls, self.sep, self.pad}) != 3:
            raise ValueError("MiniLM sequence markers unavailable")

    def __call__(self, view):
        text = " ".join(view.words)
        query = " ".join(view.request)
        if self.compiled:
            item = self.encode((text, query) if query else text, add_special_tokens=True, padding=None, truncation=None)
        else:
            item = self.encode(text, query or None, add_special_tokens=True)
        ids, types = tuple(item.ids), tuple(item.type_ids)
        if (
            not 3 <= len(ids) <= step.MAX_PIECES or len(types) != len(ids) or ids[0] != self.cls
            or ids[-1] != self.sep or ids.count(self.sep) != 1 + bool(query) or ids.count(self.cls) != 1
            or self.pad in ids or getattr(item, "overflowing", ()) or list(item.attention_mask) != [1] * len(ids)
        ):
            raise ValueError("Incomplete, padded or overlength MiniLM input")
        raw = (_locations(view.words), _locations(view.request))
        owners = []
        boundary = ids.index(self.sep)
        for j, (token, segment, interval) in enumerate(zip(ids, types, item.offsets, strict=True)):
            if segment != int(j > boundary):
                raise ValueError("Incorrect segment IDs for the current request")
            if token in (self.cls, self.sep):
                owners.append(-1)
                continue
            left, right = interval
            locations = raw[segment]
            if not 0 <= left < right <= len(locations) or locations[left] < 0 or locations[right - 1] != locations[left]:
                raise ValueError("WordPiece crosses a source token boundary")
            owners.append(locations[left] + (len(view.words) if segment else 0))
        if set(owners) != set(range(-1, len(view.words) + len(view.request))):
            raise ValueError("WordPiece alignment omitted an input word")
        return Pieces(ids, types, tuple(owners))


def combine(view, word, hidden):
    n = len(view.words)
    total = n + len(view.request)
    owners = np.asarray(word, dtype=np.intp)
    if (
        hidden.shape != (len(word), 384) or not np.isfinite(hidden).all() or not n
        or (owners < -1).any() or (owners >= total).any()
    ):
        raise ValueError("Invalid contextual token vectors")
    keep = owners >= 0
    counts = np.bincount(owners[keep], minlength=total)
    if not counts.all():
        raise ValueError("Missing word states")
    matrix = np.zeros((total, 384), np.float32)
    np.add.at(matrix, owners[keep], hidden[keep])
    matrix /= counts[:, None]
    lengths = np.linalg.norm(matrix, axis=1, keepdims=True)
    if (lengths <= 1e-8).any():
        raise ValueError("Degenerate contextual state")
    matrix /= lengths
    features = np.zeros((n, step.FEATURES), np.float32)
    features[:, :384] = matrix[:n] * math.sqrt(384)
    if view.request:
        features[:, 384] = (matrix[:n] @ matrix[n:].T).max(axis=1)
        features[:, 385] = [word in view.request for word in view.words]
    result = features.astype(STORAGE)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite contextual input")
    return result


class Encoder:
    def __init__(self, tokenize=None):
        import onnxruntime as ort

        start = perf_counter_ns()
        self.tokenize = Tokenizer() if tokenize is None else tokenize
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        for key in ("intra_op", "inter_op"):
            options.add_session_config_entry(f"session.{key}.allow_spinning", "0")
        session = ort.InferenceSession(str(original.BASE / MODEL), options, providers=["CPUExecutionProvider"])
        session.disable_fallback()
        self.names = {value.name for value in session.get_inputs()}
        if (
            session.get_providers() != ["CPUExecutionProvider"]
            or self.names not in ({"input_ids", "attention_mask"}, {"input_ids", "attention_mask", "token_type_ids"})
            or "last_hidden_state" not in [value.name for value in session.get_outputs()]
            or any(value.type != "tensor(int64)" for value in session.get_inputs())
        ):
            raise ValueError("Incompatible MiniLM CPU graph")
        self.session = session
        self.calls = self.pieces = self.elapsed = 0
        self.load_ns = perf_counter_ns() - start

    def __call__(self, view):
        start = perf_counter_ns()
        row = self.tokenize(view)
        data = {"input_ids": row.ids, "token_type_ids": row.types, "attention_mask": [1] * len(row.ids)}
        feeds = {k: np.asarray([data[k]], np.int64) for k in self.names}
        hidden, = self.session.run(["last_hidden_state"], feeds)
        if hidden.shape != (1, len(row.ids), 384) or hidden.dtype != np.float32:
            raise ValueError("Expected one context at a time")
        result = combine(view, row.word, hidden[0])
        self.calls += 1
        self.pieces += len(row.ids)
        self.elapsed += perf_counter_ns() - start
        return result

    def stats(self):
        return {"calls": self.calls, "wordpieces": self.pieces, "compute_ns": self.elapsed, "load_ns": self.load_ns}


def memory(words, largest, sentences):
    if not 0 < largest <= step.WIDTH or not 0 < sentences <= largest or words < largest:
        raise ValueError("Invalid memory planning dimensions")
    cells = largest * BATCH
    raw = words * step.FEATURES * STORAGE.itemsize
    batch = cells * step.FEATURES * 4
    workspace = 4 * batch + 4 * cells * (64 * 28 + 12 * 40 + 6 * sentences)
    reserve = 1_150_000_000
    if reserve + workspace > BUDGET:
        raise MemoryError("Estimated P84 training workspace exceeds cap")
    return {
        "bytes_on_disk": raw, "largest_words": largest, "largest_sentences": sentences,
        "max_batch_bytes": batch, "estimated_tensor_workspace": workspace, "runtime_reserve": reserve,
        "estimated_peak": reserve + workspace, "limit_bytes": BUDGET,
    }


def plan(rows, views, tokenize, guard):
    h = hashlib.sha256()
    total = peak = sentences = pieces = max_pieces = 0
    counts = {}
    signatures = {}
    for i, (row, view) in enumerate(zip(rows, views, strict=True)):
        if i % 128 == 0:
            guard()
        row.label.validate(view)
        size = len(tokenize(view).ids)
        pieces += size
        max_pieces = max(max_pieces, size)
        total += len(view.words)
        peak = max(peak, len(view.words))
        sentences = max(sentences, view.size)
        values = counts.setdefault(row.source, Counter())
        values["rows"] += 1
        values["fact"] += int(row.label.path is not None)
        values["empty_fact"] += int(row.label.path == ())
        values["rule"] += int(row.label.index is not None)
        values["empty_rule"] += int(row.label.index == -1)
        values["endpoints"] += int(row.label.signs is not None)
        signature = view.signature()
        previous = signatures.setdefault(signature, row.label)
        values["masked_conflicts"] += int(previous != row.label)
        h.update(row.item.encoded())
        h.update(step.canonical((row.source, signature, row.label.path, row.label.index, row.label.signs)))
    return {
        "training": h.hexdigest(), "rows": len(views), "unique_masked": len(signatures),
        "sources": {k: dict(v) for k, v in counts.items()},
        "words": total, "wordpieces": pieces, "max_wordpieces": max_pieces,
        **memory(total, peak, sentences),
    }


def write(stream, views, encoder, guard):
    for i, view in enumerate(views):
        if i % 16 == 0:
            guard()
        stream.write(encoder(view).tobytes(order="C"))
    guard()


class Packed:
    def __init__(self, stream, views):
        self.views = views
        self.fd = stream.fileno()
        self.offsets = np.cumsum([0, *(len(v.words) for v in views)], dtype=np.int64)
        self.offsets *= step.FEATURES * STORAGE.itemsize
        if os.fstat(self.fd).st_size != self.offsets[-1]:
            raise ValueError("Unexpected packed training size")

    def __getitem__(self, index):
        low, high = int(self.offsets[index]), int(self.offsets[index + 1])
        raw = os.pread(self.fd, high - low, low)
        if len(raw) != high - low:
            raise ValueError("Incomplete training features")
        values = np.frombuffer(raw, STORAGE).reshape(len(self.views[index].words), step.FEATURES)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite stored features")
        return values
