import argparse
import io
import json
from pathlib import Path

import numpy as np

from scripts.maptask_download import ROOT, WORK, checksum, read_checked

BASE = ROOT / "out/encoder_v6"
DEST = WORK / "embeddings"
FRONTEND = ROOT / "src/adaptive_s2s/causal_prosody.py"
BLOCK = 256
STEPS = 4


def decode(content):
    import soundfile as sf
    import soxr

    from adaptive_s2s.delivery_model import RATE, SAMPLES

    x, rate = sf.read(io.BytesIO(content), dtype="float32")
    if x.ndim != 1 or rate != 20000 or not np.isfinite(x).all():
        raise ValueError("Expected mono 20 kHz Map Task recording")
    y = soxr.resample(x, rate, RATE)
    n = len(y) // SAMPLES
    if not n:
        raise ValueError("No complete ticks")
    return y[: n * SAMPLES]


def wave(row):
    if set(row) != {"id", "path", "sha256"}:
        raise ValueError("Use opaque audio manifests only")
    return decode(read_checked(ROOT / row["path"], row["sha256"]))


def acoustics(waves):
    from adaptive_s2s.affect_runtime import tick_energy
    from adaptive_s2s.causal_prosody import extract_causal_frames

    values = [extract_causal_frames(x)[0] for x in waves]
    frames = np.concatenate(values)
    return {
        "frames": frames,
        "length": np.array([len(x) // STEPS for x in values], dtype=np.int64),
        "energy": np.concatenate([tick_energy(x) for x in waves]),
        "quality": frames[:, -1].reshape(-1, STEPS).mean(1),
    }


def encode(model, batch, width):
    import torch

    from adaptive_s2s.affect_onnx import OnnxTicks

    length = batch["length"]
    offsets = np.r_[0, length.cumsum()]
    output = np.empty((offsets[-1], width), np.float32)
    order = length.argsort()
    size = 1 if isinstance(model, OnnxTicks) else 16
    with torch.inference_mode():
        for i in range(0, len(order), size):
            chosen = order[i : i + size]
            frames = [
                torch.from_numpy(
                    batch["frames"][STEPS * offsets[j] : STEPS * offsets[j + 1]]
                )
                for j in chosen
            ]
            x = torch.nn.utils.rnn.pad_sequence(frames, batch_first=True)
            h = (
                model.encode_ticks(x)
                if hasattr(model, "encode_ticks")
                else model.encode(x)[0]
            )
            for j, hidden in zip(chosen, h, strict=True):
                output[offsets[j] : offsets[j + 1]] = hidden[: length[j]].numpy()
    if not np.isfinite(output).all():
        raise ValueError("Nonfinite encoder output")
    return output


def pool(hidden, lengths):
    if lengths.sum() != len(hidden) or np.any(lengths < 1):
        raise ValueError("Invalid tick span")
    return np.stack(
        [
            np.concatenate((x.mean(0), x.std(0), x[:4].mean(0), x[-4:].mean(0)))
            for x in np.split(hidden, lengths.cumsum()[:-1])
        ]
    )


def save_block(path, data, ids, stamp):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, ids=ids, **data, **stamp)
    tmp.replace(path)


def load_block(path, ids, stamp):
    with np.load(path, allow_pickle=False) as f:
        if not np.array_equal(ids, f["ids"]) or any(
            f[key].item() != value for key, value in stamp.items()
        ):
            raise ValueError(f"Cache fingerprint mismatch at {path}")
        return {k: f[k] for k in f.files if k not in stamp and k != "ids"}


def records(split):
    path = WORK / split
    info = json.loads((path / "integrity.json").read_bytes())
    if info["part"] != split:
        raise ValueError("Wrong split")
    digest = info["sha256"]["manifest"]
    rows = [
        json.loads(s)
        for s in read_checked(path / "manifest.jsonl", digest).splitlines()
    ]
    if (
        len({x["id"] for x in rows}) != len(rows)
        or len(rows) != info["counts"]["moves"]
    ):
        raise ValueError("Invalid move IDs or counts")
    return rows, digest


def model_path(name, override):
    from adaptive_s2s.causal_prosody import DEFAULT_CAUSAL_MODEL

    if override:
        return override
    return {
        "frames": FRONTEND,
        "v5": DEFAULT_CAUSAL_MODEL,
        "unit232": BASE / "unit232/pretrained.pt",
        "medium232": BASE / "medium232_dev/medium232_29.pt",
        "alpha157": BASE / "alpha157",
    }[name]


def network(name, path):
    from adaptive_s2s.affect_runtime import AffectRuntime
    from adaptive_s2s.causal_prosody import CAUSAL_FEATURES, load_causal_student

    if name == "frames":
        return None, CAUSAL_FEATURES
    if name == "v5":
        model = load_causal_student(path)[0].eval()
        return model, model.event_head.in_features
    runtime = AffectRuntime.load(path)
    if runtime.stem is not None:
        raise ValueError("This comparison uses only the 42-channel frontend")
    return runtime.model.eval(), runtime.model.cfg.width


def stamp_for(digest, path):
    return {
        "manifest": digest,
        "frontend": checksum(FRONTEND),
        "encoder": checksum(path / "ticks.onnx" if path.is_dir() else path),
        "schema": 1,
    }


def extract(split, name, path):
    import torch

    torch.set_num_threads(1)
    rows, digest = records(split)
    folder = DEST / split
    ids = [row["id"] for row in rows]
    stamp = stamp_for(digest, path)
    raw_stamp = stamp_for(digest, FRONTEND)
    model, width = network(name, path)
    folder.mkdir(parents=True, exist_ok=True)
    lengths = np.empty(len(rows), np.int64)
    temp = folder / f"{name}.pool.npy"
    summaries = np.lib.format.open_memmap(
        temp, mode="w+", shape=(len(ids), 4 * width), dtype="f"
    )
    for start in range(0, len(rows), BLOCK):
        ix = slice(start, start + BLOCK)
        block = folder / name / f"{start:05}.npz"
        if block.is_file():
            data = load_block(block, ids[ix], stamp)
        elif model is None:
            data = acoustics([wave(row) for row in rows[ix]])
            save_block(block, data, ids[ix], stamp)
        else:
            raw = load_block(folder / "frames" / block.name, ids[ix], raw_stamp)
            data = {"length": raw["length"], "hidden": encode(model, raw, width)}
            save_block(block, data, ids[ix], stamp)
        hidden = (
            data["frames"].reshape(-1, STEPS, width).mean(1)
            if model is None
            else data["hidden"]
        )
        lengths[ix] = data["length"]
        summaries[ix] = pool(hidden, data["length"])
        if start % (5 * BLOCK) == 0:
            print(split, name, min(start + BLOCK, len(rows)), len(rows), flush=True)
    save_block(
        folder / f"{name}.npz", {"features": summaries, "length": lengths}, ids, stamp
    )
    del summaries
    temp.unlink()
    print(
        split, name, len(ids), int(lengths.sum()), width, stamp["encoder"], flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=("pilot", "train", "dev", "test"))
    parser.add_argument("encoder")
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    if not args.encoder.isidentifier() or (args.encoder == "frames" and args.weights):
        parser.error("Invalid encoder name or weights")
    extract(args.split, args.encoder, model_path(args.encoder, args.weights))
