from __future__ import annotations

import hashlib
import json
import resource
import sys
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from time import perf_counter_ns

import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
PLAN = PROJECT / "experiments/encoder_v6/semantic_act_plan.json"
PROTOCOL = "8ee979da0030a322d2a317fb4e8da2facd17d8ca9d4c74673863313ea6b43d5b"
ROOT = PROJECT / "out/encoder_v6/semantic70"
WEIGHTS = "model_qint8_arm64.onnx"
LIMIT = int(1.8 * 1024 ** 3)


def rss():
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    size = usage if sys.platform == "darwin" else usage * 1024
    if not 0 < size <= LIMIT:
        raise MemoryError("P70 process outside memory budget")
    return size


def protocol():
    raw = PLAN.read_bytes()
    if PLAN.is_symlink() or hashlib.sha256(raw).hexdigest() != PROTOCOL:
        raise ValueError("Changed P70 protocol")
    return json.loads(raw)


def verify_assets():
    spec = protocol()["model"]
    for filename, expected in spec["files"].items():
        path = ROOT / filename
        if path.resolve() != path or not path.is_file():
            raise ValueError("Expected local P70 asset")
        if filename == WEIGHTS and path.stat().st_size != spec["onnx_bytes"]:
            raise ValueError("Changed ONNX size")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError("Changed P70 model asset")
    config = json.loads((ROOT / "config.json").read_bytes())
    if config["id2label"] != {str(i): label for i, label in enumerate(spec["classes"])}:
        raise ValueError("Unexpected NLI label order")
    return spec["files"]


class _PairTokenizer:
    def __init__(self, api):
        tokenizer = api.Tokenizer.from_file(str(ROOT / "tokenizer.json"))
        self.compiled = hasattr(tokenizer, "compile")
        if self.compiled:
            api.set_max_threads(1)
            tokenizer = tokenizer.compile()
        else:
            tokenizer.no_padding()
            tokenizer.no_truncation()
        self.token_to_id = tokenizer.token_to_id
        self._encode = tokenizer.encode

    def encode(self, unit, hypothesis, *, add_special_tokens):
        if self.compiled:
            return self._encode((unit, hypothesis), add_special_tokens=add_special_tokens, padding=None, truncation=None)
        return self._encode(unit, hypothesis, add_special_tokens=add_special_tokens)


def _runtime():
    verify_assets()
    import onnxruntime as ort
    import tokenizers

    tokenizer = _PairTokenizer(tokenizers)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    session = ort.InferenceSession(str(ROOT / WEIGHTS), options, providers=["CPUExecutionProvider"])
    session.disable_fallback()
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise ValueError("P70 requires CPU execution")
    rss()
    return tokenizer, session


class Encoder:
    def __init__(self):
        start = perf_counter_ns()
        self.tokenizer, self.session = _runtime()
        inputs = self.session.get_inputs()
        self.names = tuple(item.name for item in inputs)
        required = {"input_ids", "attention_mask"}
        if (
            set(self.names) not in (required, required | {"token_type_ids"})
            or any(item.type != "tensor(int64)" for item in inputs)
            or len(self.session.get_outputs()) != 1
        ):
            raise ValueError("Unsupported P70 graph signature")
        self.cls, self.sep, self.pad = (self.tokenizer.token_to_id(k) for k in ("[CLS]", "[SEP]", "[PAD]"))
        if None in (self.cls, self.sep, self.pad) or len({self.cls, self.sep, self.pad}) != 3:
            raise ValueError("Unexpected NLI special tokens")
        self.cache = OrderedDict()
        self.hits = self.calls = self.tokens = self.compute_ns = 0
        self.load_ns = perf_counter_ns() - start

    def clear(self):
        self.cache.clear()

    def stats(self):
        return {
            "hits": self.hits, "batches": self.calls, "pairs": 3 * self.calls,
            "padded_tokens": self.tokens, "load_ns": self.load_ns, "compute_ns": self.compute_ns,
        }

    def _feeds(self, unit, bank):
        pairs = [self.tokenizer.encode(unit, hypothesis, add_special_tokens=True) for hypothesis in bank]
        width = max(len(pair.ids) for pair in pairs)
        if not 5 <= width <= 512:
            raise ValueError("NLI pair exceeds the registered token budget")
        ids = np.full((3, width), self.pad, np.int64)
        mask = np.zeros_like(ids)
        types = np.zeros_like(ids)
        for index, pair in enumerate(pairs):
            sequence = list(pair.ids)
            length = len(sequence)
            if (
                length < 5 or sequence[0] != self.cls or sequence[-1] != self.sep
                or sequence.count(self.sep) != 2 or sequence.count(self.cls) != 1
                or self.pad in sequence or getattr(pair, "overflowing", ())
                or list(pair.attention_mask) != [1] * length or len(pair.type_ids) != length
            ):
                raise ValueError("Expected complete unpadded NLI pairs")
            ids[index, :length] = sequence
            mask[index, :length] = 1
            types[index, :length] = pair.type_ids
        values = {"input_ids": ids, "attention_mask": mask, "token_type_ids": types}
        return {name: values[name] for name in self.names}

    def __call__(self, unit, bank):
        if (
            not isinstance(unit, str) or not unit or len(bank) != 3 or len(set(bank)) != 3
            or any(not isinstance(text, str) or not text or "\0" in text for text in (unit, *bank))
        ):
            raise ValueError("Expected one unit and three distinct train references")
        key = hashlib.sha256("\0".join((unit, *bank)).encode()).digest()
        if key in self.cache:
            self.hits += 1
            self.cache.move_to_end(key)
            return self.cache[key]
        start = perf_counter_ns()
        feed = self._feeds(unit, bank)
        logits, = self.session.run(None, feed)
        if logits.shape != (3, 3) or logits.dtype.kind != "f" or not np.isfinite(logits).all():
            raise ValueError("Invalid NLI outputs")
        x = logits.astype(np.float64)
        scores = np.tanh((x - x.mean(axis=1, keepdims=True)) / 4.0)
        scores.setflags(write=False)
        self.cache[key] = scores
        if len(self.cache) > 4096:
            self.cache.popitem(last=False)
        self.calls += 1
        self.tokens += feed["input_ids"].size
        self.compute_ns += perf_counter_ns() - start
        return scores


@lru_cache(maxsize=1)
def default_encoder():
    return Encoder()
