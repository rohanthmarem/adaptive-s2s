from __future__ import annotations

import json
import math
import os
import stat
import struct
import sys
from pathlib import Path

from .common import PLAN, ROOT, Rejected, check_id, require, sha

MAX_HEADER = 1 << 20
MAX_ENTRIES = 8192
SIZES = {"F16": 2, "BF16": 2, "F32": 4}
OMITTED = ("model.visual.", "vision_tower.")
PREDICATE = ROOT / "out/encoder_v6/apple_inference/lib/mlx_lm/models/qwen3_5.py"
PREDICATE_BLOB = "83b51f826affdad30fc39599e4492d82222708e9"


def unique(pairs):
    values = dict(pairs)
    require(len(values) == len(pairs), "duplicate_key")
    return values


def descriptors(raw, payload_size):
    require(0 < len(raw) <= MAX_HEADER and raw.startswith(b"{"), "header_size")
    try:
        decoder = json.JSONDecoder(object_pairs_hook=unique)
        content = raw.decode("utf-8")
        fields, end = decoder.raw_decode(content)
    except (json.JSONDecodeError, UnicodeError, RecursionError, OverflowError):
        raise Rejected("header_json") from None
    require(not content[end:].strip(" ") and type(fields) is dict, "header_padding")
    meta = fields.pop("__metadata__", {})
    require(type(meta) is dict and all(type(v) is str for v in meta.values()), "header_metadata")
    require(0 < len(fields) <= MAX_ENTRIES, "tensor_count")
    rows = []
    for name, info in fields.items():
        require(name.isascii() and name.isprintable() and 0 < len(name) <= 512
                and type(info) is dict and set(info) == {"shape", "dtype", "data_offsets"}, "tensor_spec")
        shape, dtype, offsets = info["shape"], info["dtype"], info["data_offsets"]
        require(type(shape) is list and len(shape) <= 8
                and all(type(dim) is int and 0 < dim <= 2**31 for dim in shape), "tensor_shape")
        require(type(dtype) is str and dtype in SIZES and type(offsets) is list and len(offsets) == 2
                and all(type(n) is int for n in offsets), "tensor_type")
        lo, hi = offsets
        require(0 <= lo < hi <= payload_size and hi - lo == math.prod(shape) * SIZES[dtype], "tensor_extent")
        rows.append((lo, hi, name, dtype))
    rows.sort()
    offset = 0
    for lo, hi, _, _ in rows:
        require(lo == offset, "noncontiguous_tensor")
        offset = hi
    require(offset == payload_size, "payload_extent")
    return rows


def total(rows):
    return {"tensors": len(rows), "bytes": sum(hi - lo for lo, hi, _, _ in rows)}


def accounting(matrix, omitted):
    retained = {"bytes": 0, "tensors": 0}
    cast = {"source": 0, "target": 0, "tensors": 0}
    mandatory = 0
    fp16 = 0
    legal = {source + "_to_" + target for source in SIZES for target in ("F16", "F32")}
    require(set(matrix) <= legal and matrix, "cast_key")
    for name, stats in matrix.items():
        source, target = name.split("_to_")
        require(set(stats) == {"source", "target", "tensors", "largest_source"}
                and all(type(n) is int and n > 0 for n in stats.values()), "cast_fields")
        size, converted, count, biggest = (stats[key] for key in ("source", "target", "tensors", "largest_source"))
        require(size % SIZES[source] == biggest % SIZES[source] == 0
                and converted == size // SIZES[source] * SIZES[target]
                and biggest + (count - 1) * SIZES[source] <= size <= biggest * count, "cast_size")
        retained["bytes"] += size
        retained["tensors"] += count
        if source != target:
            for key in cast:
                cast[key] += stats[key]
        if source == "BF16":
            mandatory += size
        if source == "F16":
            fp16 += size
    require(set(omitted) == set(retained) and all(type(n) is int and n >= 0 for n in omitted.values()), "omissions")
    payload = {key: retained[key] + omitted[key] for key in retained}
    require(payload["tensors"] <= MAX_ENTRIES, "tensor_count")
    return {"payload": payload, "text": retained, "omitted": omitted, "matrix": matrix,
            "mandatory_bf16_source_bytes": mandatory, "all_retained_fp16": fp16 == retained["bytes"],
            "same_dtype_bytes": retained["bytes"] - cast["source"], "cast": cast,
            "postcast_payload_bytes": retained["bytes"] - cast["source"] + cast["target"],
            "all_resident_text_plus_cast_bytes": retained["bytes"] + cast["target"],
            "maximum_avoidable_cast_source_bytes": cast["source"], "guaranteed_memory_saving_bytes": 0,
            "predicate_blob": PREDICATE_BLOB, "runtime_import_verified": False}


def footprint(rows):
    matrix, excluded = {}, []
    for lo, hi, name, dtype in rows:
        if name.startswith(OMITTED):
            excluded.append((lo, hi, name, dtype))
            continue
        target = "F32" if name.endswith("A_log") else "F16"
        key = dtype + "_to_" + target
        stats = matrix.setdefault(key, {"tensors": 0, "source": 0, "target": 0, "largest_source": 0})
        stats["tensors"] += 1
        stats["source"] += hi - lo
        stats["target"] += (hi - lo) // SIZES[dtype] * SIZES[target]
        stats["largest_source"] = max(stats["largest_source"], hi - lo)
    return accounting(matrix, total(excluded))


def read_header(fd):
    before = os.fstat(fd)
    require(stat.S_ISREG(before.st_mode) and 8 < before.st_size < 16 * 1024**3, "weight_file")
    prefix = os.pread(fd, 8, 0)
    require(len(prefix) == 8, "short_prefix")
    size, = struct.unpack("<Q", prefix)
    require(0 < size <= MAX_HEADER and 8 + size < before.st_size, "header_length")
    raw = os.pread(fd, size, 8)
    require(len(raw) == size, "short_header")
    value = footprint(descriptors(raw, before.st_size - 8 - size))
    after = os.fstat(fd)
    require(before.st_size == after.st_size and before.st_mtime_ns == after.st_mtime_ns
            and before.st_ctime_ns == after.st_ctime_ns, "changed_weight")
    return {**value, "file_bytes": before.st_size, "header_bytes_read": size + 8,
            "header_sha256": sha(prefix + raw), "payload_bytes_read": 0, "payload_verified": False}


def cached_weight():
    decoder = PLAN["decoder"]
    require(len(decoder["weights"]) == 1, "weight_count")
    name, digest = next(iter(decoder["weights"].items()))
    require(Path(name).name == name and name.endswith(".safetensors"), "weight_name")
    repo = Path.home() / ".cache/huggingface/hub" / ("models--" + decoder["repository"].replace("/", "--"))
    target = repo / "snapshots" / decoder["revision"] / name
    canonical = target.resolve(strict=True)
    require(canonical in (target, repo / "blobs" / check_id(digest)), "weight_redirect")
    return canonical


def inspect():
    from .guard import git_blob

    require(sys.flags.no_site and os.environ.get("P30_HEADER_SUPERVISOR") == str(os.getppid()), "supervisor")
    require(PREDICATE.resolve() == PREDICATE and PREDICATE.stat().st_size <= MAX_HEADER
            and git_blob(PREDICATE) == PREDICATE_BLOB, "predicate_source")
    fd = os.open(cached_weight(), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        return read_header(fd)
    finally:
        os.close(fd)


def validate(value):
    check_id(value["header_sha256"])
    calculated = accounting(value["matrix"], value["omitted"])
    length = value["header_bytes_read"]
    require(type(length) is int and 8 < length <= 8 + MAX_HEADER, "header_length")
    expected = {**calculated, "header_bytes_read": length, "header_sha256": value["header_sha256"],
                "file_bytes": length + calculated["payload"]["bytes"], "payload_bytes_read": 0,
                "payload_verified": False}
    require(value == expected, "header_totals")


if __name__ == "__main__":
    from .common import show

    try:
        result = inspect()
        validate(result)
        show(result)
    except (OSError, ValueError, RecursionError) as error:
        show({"rejected": str(error) if isinstance(error, Rejected) else type(error).__name__})
        raise SystemExit(1) from None
