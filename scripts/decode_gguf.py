import hashlib
import struct
from dataclasses import dataclass, replace

from inkling_decode import ADAPTER, Q2, Q4_NAME, cached_model


@dataclass(frozen=True)
class Header:
    file_bytes: int
    directory_offset: int
    data_offset: int
    header_sha256: str


HEADERS = {
    Q2.name: Header(9138716608, 11931796, 11979968, "8844446bcb0013f823b8c21af7848093b6e2d517c3c4e4ee6529308a08cc23cb"),
    Q4_NAME: Header(
        16610544608, 11931585, 11979744, "0aabe10e7a0c4e894b8205fe5c8fe94c3b4da6098c402e1be19fbe6633ef4f66"
    ),
    ADAPTER.name: Header(9801184, 271, 19936, "7d4266ad3507abed8effb6ca48180dee81f2afe5a6cb262dd1072fa10a27c7ed"),
}


@dataclass(frozen=True)
class Tensor:
    shape: tuple[int, ...]
    ggml_type: int
    field: int
    offset: int
    size: int = 0


def directory(header, start, file_bytes):
    magic, version, count = struct.unpack_from("<4sIQ", header)
    if magic != b"GGUF" or version != 3 or len(header) % 32:
        raise ValueError("Expected aligned GGUF v3")
    tensors = {}
    pos = start
    for _ in range(count):
        n = struct.unpack_from("<Q", header, pos)[0]
        pos += 8
        name = header[pos : pos + n].decode()
        pos += n
        rank = struct.unpack_from("<I", header, pos)[0]
        if not name or name in tensors or rank not in range(1, 5):
            raise ValueError(f"Invalid GGUF entry {name}")
        pos += 4
        shape = struct.unpack_from("<" + "Q" * rank, header, pos)
        pos += 8 * rank
        dtype, offset = struct.unpack_from("<IQ", header, pos)
        tensors[name] = Tensor(shape, dtype, pos, offset)
        pos += 12
    ordered = sorted(tensors, key=lambda name: tensors[name].offset)
    if (pos + 31) // 32 * 32 != len(header) or not ordered or tensors[ordered[0]].offset:
        raise ValueError("Unexpected data offset")
    ends = [tensors[k].offset for k in ordered[1:]] + [file_bytes - len(header)]
    result = {}
    for name, end in zip(ordered, ends, strict=True):
        entry = tensors[name]
        if end <= entry.offset or end % 32:
            raise ValueError(f"Invalid extent for {name}")
        result[name] = replace(entry, size=end - entry.offset)
    return result


def read_index(path, spec):
    if path.stat().st_size != spec.file_bytes:
        raise ValueError(f"Unexpected file size for {path}")
    with path.open("rb", buffering=0) as stream:
        header = stream.read(spec.data_offset)
    if hashlib.sha256(header).hexdigest() != spec.header_sha256:
        raise ValueError(f"Header SHA-256 mismatch for {path}")
    return header, directory(header, spec.directory_offset, spec.file_bytes)


def adapter_targets(compact, donor, adapter):
    if compact.keys() != donor.keys() or any(compact[k].shape != donor[k].shape for k in compact):
        raise ValueError("Mismatched base model tensors")
    names = {k.removesuffix(".lora_a") for k in adapter if k.endswith(".lora_a")}
    if not names or set(adapter) != {f"{k}.lora_{part}" for k in names for part in ("a", "b")}:
        raise ValueError("Expected complete LoRA pairs")
    for name in names:
        a, b = adapter[name + ".lora_a"], adapter[name + ".lora_b"]
        src = donor[name]
        inputs, outputs = src.shape
        if (a.shape, b.shape, a.ggml_type, b.ggml_type) != ((inputs, 8), (8, outputs), 1, 1):
            raise ValueError(f"Incompatible rank-8 FP16 adapter for {name}")
        if src.ggml_type != 8 or src.size * 32 != inputs * outputs * 34:
            raise ValueError(f"Expected Q8_0 base for {name}")
    return names


def local_weights():
    header, q2 = read_index(Q2, HEADERS[Q2.name])
    _, q4 = read_index(cached_model(), HEADERS[Q4_NAME])
    _, adapter = read_index(ADAPTER, HEADERS[ADAPTER.name])
    targets = adapter_targets(q2, q4, adapter)
    if targets != {
        f"blk.{block}.attn_{part}.weight" for block in range(24) for part in ("gate", "k", "output", "q", "rel", "v")
    }:
        raise ValueError("Expected six adapted attention projections in every physical block")
    return header, q2, q4, targets
