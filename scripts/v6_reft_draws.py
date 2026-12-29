import hashlib
import json
import math
import platform
import sys
from pathlib import Path

import torch

SEED = 291410
SHAPES = {"read": (2, 1024), "codes": (5, 2), "write": (1024, 2)}


def generate(seed):
    rng = torch.Generator(device="cpu").manual_seed(seed)

    def normal(key):
        return torch.randn(*SHAPES[key], dtype=torch.float32, device="cpu", generator=rng)

    initial = {
        "read": normal("read") / math.sqrt(1024),
        "codes": normal("codes"),
        "write": torch.zeros(*SHAPES["write"], device="cpu", dtype=torch.float32),
    }
    if sys.byteorder != "little" or not all(torch.isfinite(x).all() for x in initial.values()):
        raise ValueError("Expected finite little-endian initialization")
    return {k: t.numpy().tobytes(order="C") for k, t in initial.items()}


def digest(raw):
    if tuple(raw) != tuple(SHAPES):
        raise ValueError("Unexpected parameter order")
    h = hashlib.sha256()
    for name, shape in SHAPES.items():
        if len(raw[name]) != 4 * math.prod(shape):
            raise ValueError("Unexpected draw size")
        h.update(json.dumps([name, "torch.float32", shape], separators=(",", ":")).encode())
        h.update(raw[name])
    return h.hexdigest()


def write(path):
    a, b = generate(SEED), generate(SEED)
    if a != b:
        raise ValueError("Unstable CPU draws")
    result = {
        "file": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "version": str(torch.__version__),
        "seed": SEED,
        "platform": platform.machine(),
        "before": digest(a),
        "same": True,
        "raw": b"".join(a.values()).hex(),
    }
    with path.open("x", encoding="ascii") as target:
        target.write(json.dumps(result, sort_keys=True) + "\n")
    print("initialized", result["platform"], result["version"], result["before"])


if __name__ == "__main__":
    write(Path("/content/reft_draws.json"))
