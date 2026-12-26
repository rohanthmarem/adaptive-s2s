import argparse
import json
from pathlib import Path

import numpy as np
from e2v_features import datasets, digest
from train_causal_v4 import _load_audio_16k
from v6_data import WORK

from adaptive_s2s.causal_prosody import extract_causal_frames

VIEWS = ("down12", "up12", "rms30", "rms44")


def level(audio):
    return 10 * np.log10(max(float(np.mean(audio ** 2)), 1e-12))


def scale(audio, mode):
    db = level(audio)
    delta = {"down12": -12, "up12": 12, "rms30": -30 - db, "rms44": -44 - db}[mode]
    factor = min(10 ** (min(delta, 30) / 20), 0.999 / max(1e-7, float(np.max(np.abs(audio)))))
    return audio * np.float32(factor)


def quantized(audio, length):
    frames = extract_causal_frames(audio)[0][:length]
    if len(frames) != length or not np.isfinite(frames).all():
        raise ValueError("Recomputed frames do not match reference length")
    return np.rint(np.clip(frames.astype(np.float16).astype(np.float32), -4, 4) * 31.75).astype(np.int8)


def build(path, out):
    clips = [r for r in datasets()[0] if r["split"] in {"train", "validation"}]
    with np.load(path) as data:
        fields = dict(data)
    expected = np.array([r["split"] == "train" for r in clips])
    if not np.array_equal(fields["ids"], [r["id"] for r in clips]) or not np.array_equal(fields["train"], expected):
        raise ValueError("Gain views must be restricted to the original training split")
    offsets = np.r_[0, np.cumsum(fields["ticks"] * 4)]
    n = fields["ticks"][expected].sum() * 4
    variants = np.empty((len(VIEWS), n, 42), dtype=np.int8)
    cursor = 0
    for j, i in enumerate(np.flatnonzero(expected)):
        audio = _load_audio_16k(Path(clips[i]["path"]))
        a, b = offsets[i : i + 2]
        reference = quantized(audio, b - a)
        if not np.array_equal(reference, fields["frames"][a:b]):
            raise ValueError(f"Recomputed input mismatch at {clips[i]['id']}")
        for index, mode in enumerate(VIEWS):
            variants[index, cursor:cursor + b - a] = quantized(scale(audio, mode), b - a)
        cursor += b - a
        if (j + 1) % 500 == 0:
            print(j + 1, expected.sum(), cursor, flush=True)
    if cursor != n:
        raise ValueError("Incorrect number of training frames")
    tmp = out.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **fields, gain_views=variants, gain_modes=VIEWS)
    tmp.replace(out)
    print("views", list(VIEWS), n, digest(path), digest(out), out.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=WORK / "posteriors.npz")
    p.add_argument("--out", type=Path, default=WORK / "gain.npz")
    args = p.parse_args()
    build(args.data, args.out)
