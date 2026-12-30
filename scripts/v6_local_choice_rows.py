from __future__ import annotations

import hashlib
import json
import os
import struct
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np


PACK = Path("experiments/decode/fast_rule/pack.json")
LOCK = Path("experiments/encoder_v6/qwen_lock.json")
PLAN = LOCK.with_name("local_choice_plan.json")
ROOT = Path("out/encoder_v6")
SHARD = "model.safetensors-00001-of-00001.safetensors"
INDEX = "model.safetensors.index.json"
NAME = "model.language_model.embed_tokens.weight"
WIDTH = 1024


def _hash(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(65536), b""):
        digest.update(chunk)
    return digest.hexdigest()


def _stamp(stream):
    stat = os.fstat(stream.fileno())
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _base(stream, pin):
    if (
        stream.tell() != 0 or _stamp(stream)[2] != pin["shard_bytes"]
        or _hash(stream) != pin["shard_sha256"]
    ):
        raise ValueError("Wrong Qwen shard")
    size, = struct.unpack("<Q", os.pread(stream.fileno(), 8, 0))
    if size != pin["header_bytes"] or not 0 < size <= 4 * 2**20:
        raise ValueError("Wrong embedding header size")
    target = json.loads(os.pread(stream.fileno(), size, 8))[NAME]
    start, end = target["data_offsets"]
    if (
        pin["tensor"] != NAME or target != pin["layout"] or target["dtype"] != "BF16"
        or target["shape"] != [248320, WIDTH] or pin["row_bytes"] != 2 * WIDTH
        or end - start != 248320 * 2 * WIDTH or 8 + size + start != pin["offset_in_file"]
    ):
        raise ValueError("Changed D33 embedding layout")
    return 8 + size + start


def _row(stream, base, token):
    if type(token) is not int or not 0 <= token < 248320:
        raise ValueError("Invalid token index")
    data = os.pread(stream.fileno(), WIDTH * 2, base + WIDTH * 2 * token)
    if len(data) != WIDTH * 2:
        raise ValueError("Incomplete Qwen row")
    bits = np.frombuffer(data, dtype="<u2").astype("<u4") << np.uint32(16)
    vector = bits.view("<f4").astype(np.float64)
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("Invalid Qwen embedding")
    return vector / norm


def _lookup(stream, base, tokenizer):
    @lru_cache(maxsize=1024)
    def word(value):
        forms = []
        for prefix in (" ", ""):
            ids = tokenizer.encode(prefix + value, add_special_tokens=False).ids
            if not ids:
                raise ValueError("Empty tokenization")
            forms.append(sum((_row(stream, base, k) for k in ids), np.zeros(WIDTH)) / len(ids))
        vector = forms[0] + forms[1]
        vector /= max(np.linalg.norm(vector), 1e-12)
        vector.flags.writeable = False
        return vector

    return word


@contextmanager
def reader():
    from tokenizers import Tokenizer
    from scripts.v6_prosem import committed as sha
    from scripts.v6_rav_ratings_data import committed

    pins = committed(PLAN)["pins"]
    if any(sha(k) != pins[str(k)] for k in (PACK, LOCK)):
        raise ValueError("Changed P58 asset receipts")
    pin = committed(PACK)["checkpoint"]
    folder = ROOT / "rule_transfer/backbone" / pin["revision"]
    vocab = ROOT / "qwen/0.8B" / pin["revision"] / "tokenizer.json"
    index, shard = folder / INDEX, folder / SHARD
    for path in (vocab, index, shard):
        if path.resolve() != path.absolute() or not path.is_file():
            raise ValueError("Missing or redirected P58 asset")
    with index.open("rb") as manifest, vocab.open("rb") as lexicon:
        original = _stamp(lexicon)
        if (
            _hash(manifest) != pin["index_sha256"]
            or _hash(lexicon) != committed(LOCK)["inputs"]["tokenizer"]["tokenizer.json"]
        ):
            raise ValueError("Wrong Qwen tokenizer or tensor index")
        manifest.seek(0)
        if json.load(manifest)["weight_map"][NAME] != SHARD:
            raise ValueError("Inconsistent Qwen embedding index")
        tokenizer = Tokenizer.from_file(str(vocab))
        if original != _stamp(lexicon) or vocab.stat().st_ino != original[1]:
            raise ValueError("Qwen tokenizer changed during load")
    with shard.open("rb", buffering=0) as stream:
        before = _stamp(stream)
        base = _base(stream, pin)
        rows = _lookup(stream, base, tokenizer)
        try:
            yield rows
        finally:
            rows.cache_clear()
            if _stamp(stream) != before:
                raise ValueError("Qwen shard changed during lookup")
