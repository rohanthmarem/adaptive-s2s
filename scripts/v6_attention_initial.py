import hashlib
import math
from pathlib import Path

import numpy as np

ARCHIVE = Path("out/encoder_v6/tone/attention/initial/seedt429.npz")
EXPECTED = "556b62e5755398bb229f9731f3559516913d3f320a451cad86ebc6ae9f5789ab"


def checksum(arrays):
    return hashlib.sha256(b"".join(v.tobytes() for v in arrays.values())).hexdigest()


def read(path, shapes, expected):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 200000:
        raise ValueError("Missing verified x86 initialization")
    with np.load(path, allow_pickle=False) as z:
        if sorted(z.files) != sorted(shapes):
            raise ValueError("Incorrect initialization keys")
        out = {k: z[k] for k in shapes}
    if (
        any(v.shape != shapes[k] or v.dtype != np.dtype("<f4") for k, v in out.items())
        or checksum(out) != expected
    ):
        raise ValueError("Changed initialization")
    return out


def draw(seed):
    import torch

    generator = torch.Generator(device="cpu").manual_seed(seed)
    options = {"generator": generator, "device": "cpu", "dtype": torch.float32}
    base = {}
    for i in (19, 23):
        for p, width, size in (("v_proj", 1024, 512), ("o_proj", 2048, 1024)):
            name = f"projections.{i}_{p}."
            base[name + "A"] = (torch.randn(4, width, **options) / math.sqrt(width)).numpy()
            base[name + "B"] = np.zeros((size, 4), np.float32)
            base[name + "G"] = (torch.randn(4, 4, **options) * 0.02).numpy()
    return base


def reference(seed):
    if seed != 296209:
        raise ValueError("Unregistered seed")
    import torch

    arrays = draw(seed)
    if checksum(arrays) != EXPECTED:
        arrays = read(ARCHIVE, {k: v.shape for k, v in arrays.items()}, EXPECTED)
    return {k: torch.from_numpy(v) for k, v in arrays.items()}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--export", required=True, type=Path)
    target = parser.parse_args().export
    generated = draw(296209)
    if checksum(generated) != EXPECTED:
        raise ValueError("Recreate on the original x86 PyTorch 2.14.1 host architecture")
    with target.open("xb") as f:
        np.savez(f, **generated)
    print(checksum(generated))
