from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

from . import weight_header as header
from .common import PLAN, ROOT, check_id, pin, require, sha, verify_files
from .guard import git_blob


BLOCK = 1024 * 1024
TARGETS = {"F16": "<f2", "F32": "<f4"}


@dataclass(frozen=True)
class Weight:
    name: str
    shape: tuple[int, ...]
    source: str
    target: str
    size: int
    digest: str

    def identity(self):
        return [self.name, self.shape, self.source, self.target, self.size, self.digest]


def cpu_cast(block, source, target):
    import numpy as np

    require(source in header.SIZES and target in TARGETS and len(block) % header.SIZES[source] == 0, "dtype")
    if source == "BF16":
        bits = np.frombuffer(block, "<u2").astype("<u4")
        bits <<= 16
        values = bits.view("<f4")
    else:
        values = np.frombuffer(block, TARGETS[source])
    require(np.all(np.isfinite(values)), "nonfinite_source")
    with np.errstate(over="ignore", under="ignore"):
        converted = values.astype(TARGETS[target], copy=False)
    require(np.all(np.isfinite(converted)), "nonfinite_cast")
    return memoryview(converted).cast("B")


def stamp(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def reference(fd, inventory, expected_sha256, block_size=BLOCK):
    require(type(block_size) is int and 4 <= block_size <= BLOCK and not block_size % 4, "block_size")
    before = stamp(os.fstat(fd))
    header.validate(inventory)
    require(header.read_header(fd) == inventory, "inventory_changed")
    start = inventory["header_bytes_read"]
    prefix = os.pread(fd, start, 0)
    require(len(prefix) == start and sha(prefix) == inventory["header_sha256"], "prefix_changed")
    rows = header.descriptors(prefix[8:], inventory["payload"]["bytes"])
    specs = json.loads(prefix[8:], object_pairs_hook=header.unique)
    original = hashlib.sha256(prefix)
    retained = []
    for lo, hi, name, dtype in rows:
        keep = not name.startswith(header.OMITTED)
        target = "F32" if name.endswith("A_log") else "F16"
        digest = hashlib.sha256()
        for pos in range(lo, hi, block_size):
            count = min(hi - pos, block_size)
            raw = os.pread(fd, count, start + pos)
            require(len(raw) == count, "short_weight")
            original.update(raw)
            if keep:
                digest.update(cpu_cast(raw, dtype, target))
        if keep:
            size = (hi - lo) // header.SIZES[dtype] * header.SIZES[target]
            retained.append(Weight(name, tuple(specs[name]["shape"]), dtype, target, size, digest.hexdigest()))
    require(stamp(os.fstat(fd)) == before and original.hexdigest() == check_id(expected_sha256), "weight_digest")
    require(len(retained) == inventory["text"]["tensors"]
            and sum(w.size for w in retained) == inventory["postcast_payload_bytes"], "weight_totals")
    return retained


def identity(weights):
    return pin([w.identity() for w in weights])


def materialize(tensors, weights, predicate, cast, digest):
    expected = {w.name for w in weights}
    require(len(expected) == len(weights) and expected, "weight_names")
    for name in list(tensors):
        if name.startswith(header.OMITTED):
            del tensors[name]
    require(set(tensors) == expected, "tensor_inventory")
    order = tuple(tensors)
    text = {}
    for weight in sorted(weights, key=lambda w: -w.size):
        name = weight.name
        require(("F16" if predicate(name) else "F32") == weight.target, "runtime_predicate")
        value = cast(tensors.pop(name), weight)
        require(tuple(value.shape) == weight.shape and digest(value, weight) == weight.digest, "cast_mismatch")
        text[name] = value
    require(not tensors, "leftover_weights")
    return {name: text[name] for name in order}


def mlx_text(mx, tensors, weights, predicate):
    import numpy as np

    formats = {"BF16": mx.bfloat16, "F16": mx.float16, "F32": mx.float32}

    def cast(value, weight):
        require(value.dtype == formats[weight.source] and tuple(value.shape) == weight.shape, "tensor_descriptor")
        converted = value.astype(formats[weight.target])
        mx.eval(converted)
        return converted

    def digest(value, weight):
        require(value.dtype == formats[weight.target] and value.nbytes == weight.size, "runtime_dtype")
        state = hashlib.sha256()
        flat = value.reshape(-1)
        chunk = BLOCK // header.SIZES[weight.target]
        for pos in range(0, flat.size, chunk):
            slab = np.asarray(flat[pos:pos + chunk])
            require(slab.dtype == np.dtype(TARGETS[weight.target]) and slab.nbytes <= BLOCK, "readback_dtype")
            state.update(memoryview(slab).cast("B"))
        return state.hexdigest()

    return materialize(tensors, weights, predicate, cast, digest)


def load_checked(path, fd, weights, inventory, expected_hash):
    import mlx.core as mx
    from mlx_lm.models import qwen3_5
    from inkling_duplex import apple_generation

    from .recognition import snapshot

    decoder = PLAN["decoder"]
    folder = snapshot(decoder)
    verify_files(folder, {"config.json": decoder["tokenizer"]["config.json"]})
    config = json.loads((folder / "config.json").read_bytes())
    require(config["model_type"] == "qwen3_5" and path == header.cached_weight()
            and stamp(os.stat(path)) == stamp(os.fstat(fd)), "checkpoint_path")
    module = Path(qwen3_5.__file__).resolve()
    require(module.suffix == ".py" and module.stat().st_size <= BLOCK and git_blob(module) == header.PREDICATE_BLOB
            and qwen3_5.Model.__module__ == qwen3_5.__name__, "predicate_source")
    runtime = ROOT / "src/inkling_duplex/apple_generation.py"
    require(Path(apple_generation.__file__).resolve() == runtime,
            "decoder_path")
    model = qwen3_5.Model(qwen3_5.ModelArgs.from_dict(config))
    tensors = mx.load(str(path), format="safetensors")
    require(len(tensors) == inventory["payload"]["tensors"], "loaded_count")
    text = mlx_text(mx, tensors, weights, model.cast_predicate)
    require(identity(weights) == expected_hash, "reference_pin")
    model.load_weights(list(model.sanitize(text).items()), strict=True)
    model.eval()
    model.freeze()
    mx.eval(model.parameters())
    return apple_generation.AppleDecoder(model)


def verify(inventory, expected_hash=None):
    path = header.cached_weight()
    start = time.perf_counter_ns()
    digest = next(iter(PLAN["decoder"]["weights"].values()))
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        before = stamp(os.fstat(fd))
        weights = reference(fd, inventory, digest)
        reference_pin = identity(weights)
        ready = time.perf_counter_ns()
        report = {"reference_pin": reference_pin, "tensors": len(weights), "bytes": sum(w.size for w in weights),
                  "checkpoint": digest, "reference_ns": ready - start}
        decoder = None
        if expected_hash is not None:
            require(check_id(expected_hash) == reference_pin, "reference_pin")
            decoder = load_checked(path, fd, weights, inventory, expected_hash)
            report["load_and_compare_ns"] = time.perf_counter_ns() - ready
            report["checkpoint_layout"] = "blob" if path.name == digest else "snapshot"
        require(stamp(os.fstat(fd)) == before == stamp(os.stat(path)), "checkpoint_changed")
        return decoder, report
    finally:
        os.close(fd)
