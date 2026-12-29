import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import torch


def capture(folder):
    folder.mkdir(parents=True, exist_ok=False)
    seed = 291205
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        codes = torch.randn(5, 8, 1024, device="cpu", dtype=torch.float32)
    header = json.dumps(["codes", str(codes.dtype), list(codes.shape)], separators=(",", ":"))
    values = codes.numpy()
    name = folder / "codes.npy"
    np.save(name, values, allow_pickle=False)
    stamp = {
        "seed": seed,
        "shape": list(codes.shape),
        "machine": platform.machine(),
        "torch": str(torch.__version__),
        "isa": torch.backends.cpu.get_cpu_capability(),
        "checksum": hashlib.sha256(name.read_bytes()).hexdigest(),
        "initial": hashlib.sha256(header.encode() + values.tobytes()).hexdigest(),
    }
    (folder / "seed.json").write_text(json.dumps(stamp, sort_keys=True, indent=2) + "\n")
    return stamp


if __name__ == "__main__":
    print(json.dumps(capture(Path("/content/seed_replay"))))
