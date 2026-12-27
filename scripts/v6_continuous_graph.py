import argparse
import time
from pathlib import Path

import numpy as np
import torch

from adaptive_s2s import affect_onnx, overlap_encoder
from adaptive_s2s.affect_runtime import AffectRuntime
from adaptive_s2s.continuous_events import blocked_encode
from adaptive_s2s.overlap_encoder import OverlapEncoder
from scripts.v6_cache import cached, digest, save
from scripts.v6_continuous_data import ROOT, sessions, verify

BUNDLE = Path("out/encoder_v6/gamma232")
OUTPUT = ROOT / "gamma_int8"


def paths(row):
    frame = Path(row["folder"]) / "causal" / (row["meeting"] + ".npy")
    path = OUTPUT / (row["meeting"] + ".npz")
    meta = {
        "frames": digest(frame),
        "ticks": row["ticks"],
        "graph": digest(BUNDLE / "ticks.onnx"),
        "weights": digest(BUNDLE / "readout.pt"),
        "stream": digest(Path(overlap_encoder.__file__)),
        "backend": digest(Path(affect_onnx.__file__)),
        "builder": digest(Path(__file__)),
    }
    return frame, path, meta


def load(row):
    _, path, meta = paths(row)
    if not cached(path, meta):
        raise ValueError(f"Missing or stale deployed stream {path}")
    with np.load(path, allow_pickle=False) as raw:
        return raw["hidden"]


@torch.inference_mode()
def check(model, frames):
    n = min(128, frames.size(0) // 4)
    sample = frames[: n * 4]
    blocked = blocked_encode(model, sample, batch=1)
    for packet in [1, 7, n]:
        stream = OverlapEncoder(model)
        h = torch.cat([stream.encode(b[None]) for b in sample.split(4 * packet)], 1)
        torch.testing.assert_close(h[0], blocked, atol=0, rtol=0)


@torch.inference_mode()
def cache(model, row):
    frames, path, meta = paths(row)
    if cached(path, meta):
        return False
    x = torch.from_numpy(np.load(frames)).float()
    if x.shape != (4 * row["ticks"], 42) or not x.isfinite().all():
        raise ValueError(f"Invalid frames {frames}")
    check(model, x)
    hidden = OverlapEncoder(model).encode(x[None])[0]
    if hidden.shape != (row["ticks"], model.cfg.width):
        raise ValueError("Invalid deployed hidden trajectory")
    save(path, meta, {"hidden": hidden.numpy()})
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--splits",
        nargs="+",
        default=["validation", "test", "sbc"],
        choices=["validation", "test", "sbc"],
    )
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    torch.set_num_threads(1)
    verify()
    runtime = AffectRuntime.load(BUNDLE)
    if runtime.stem:
        raise ValueError("Only acoustic feature models are supported")
    data = [r for split in args.splits for r in sessions(split)][: args.limit]
    start = time.monotonic()
    for i, row in enumerate(data, 1):
        built = cache(runtime.model, row)
        print(
            i,
            len(data),
            row["ticks"],
            built,
            round(time.monotonic() - start, 2),
            flush=True,
        )


if __name__ == "__main__":
    main()
