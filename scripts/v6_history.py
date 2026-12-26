import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from e2v_features import datasets, digest
from train_causal_v4 import _load_audio_16k
from v6_data import WORK
from v6_gain import scale

from adaptive_s2s.causal_prosody import CausalAcousticState, extract_causal_frames
from adaptive_s2s.delivery_model import SAMPLES


def excerpts(wave, compact):
    clipped = wave[:len(wave) // SAMPLES * SAMPLES].reshape(-1, SAMPLES)
    if compact and len(clipped):
        energy = (clipped**2).mean(1)
        keep = np.flatnonzero(energy > max(1e-9, float(energy.max()) * 0.002))
        if len(keep):
            clipped = clipped[max(0, keep[0] - 1):keep[-1] + 2]
    if not len(clipped) or not np.isfinite(clipped).all():
        raise ValueError("Invalid audio")
    return clipped.reshape(-1)


def pack(rows, read, seed=20261226):
    speakers = defaultdict(list)
    for i, r in enumerate(rows):
        if r["split"] == "train":
            speakers[r["corpus"], r["speaker"]].append(i)
    if not speakers:
        raise ValueError("Expected development training speakers")
    rng = np.random.default_rng(seed)
    blocks, ranges = [], []
    offset = 0
    for group, speaker in enumerate(sorted(speakers)):
        clips = {i: read(rows[i]) for i in speakers[speaker]}
        for compact in (False, True):
            state = CausalAcousticState()
            first = offset
            for i in rng.permutation(sorted(clips)):
                wave = excerpts(clips[i], compact)
                if compact:
                    mode = rng.choice(["down12", "up12", "rms30", "rms44", "original"])
                    if mode != "original":
                        wave = scale(wave, mode)
                gap = rng.integers(0, 3 if compact else 6) if offset != first else 0
                signal = np.pad(wave, (int(gap) * SAMPLES, 0))
                frames, _, state = extract_causal_frames(signal, state)
                if len(frames) != len(signal) // SAMPLES * 4 or not np.isfinite(frames).all():
                    raise ValueError("Misaligned audio")
                blocks.append(np.rint(np.clip(frames, -4, 4) * 31.75).astype(np.int8))
                offset += len(frames) // 4
                ranges.append([i, first, offset - len(wave) // SAMPLES, offset, group, int(compact)])
        if (group + 1) % 10 == 0:
            print(group + 1, "speakers", len(ranges), "presentations", flush=True)
    return {"history_ranges": np.array(ranges, dtype=np.int64),
            "history_frames": np.concatenate(blocks).reshape(-1, 4, 42)}


def build(source, destination):
    clips = [r for r in datasets()[0] if r["split"] in {"train", "validation"}]
    with np.load(source) as d:
        fields = dict(d)
    if (not np.array_equal(fields["ids"], [r["id"] for r in clips])
            or not np.array_equal(fields["train"], [r["split"] == "train" for r in clips])):
        raise ValueError("Unmatched training archive")
    history = pack(clips, lambda r: _load_audio_16k(Path(r["path"])))
    tmp = destination.with_suffix(".part.npz")
    np.savez_compressed(tmp, **fields, **history)
    tmp.replace(destination)
    print(history["history_frames"].shape, history["history_ranges"].shape, digest(source), digest(destination))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--data", type=Path, default=WORK / "gain.npz")
    cli.add_argument("--out", type=Path, default=WORK / "history.npz")
    args = cli.parse_args()
    build(args.data, args.out)
