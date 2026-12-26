import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from e2v_features import ROOT, WEIGHTS, digest
from train_causal_v4 import _load_audio_16k
from v6_data import WORK, aligned, pack

from adaptive_s2s.causal_frontend import CausalSpeechStem


def original():
    path = ROOT / "emotion2vec_base.pt"
    if digest(path) != WEIGHTS:
        raise ValueError("Expected the SSL-only emotion2vec_base checkpoint")
    model = CausalSpeechStem()
    model.load_frontend(torch.load(path, weights_only=True, mmap=True, map_location="cpu")["model"])
    return model.requires_grad_(False).eval()


@torch.inference_mode()
def encode(rows, stem, device, dest, batch=12):
    dest.mkdir(parents=True, exist_ok=True)
    frame_count = sum(4 * r["n_ticks"] for r in rows)
    target = dest / "conv.npy"
    progress = dest / "conv.json"
    ids = [r["id"] for r in rows]
    if progress.exists():
        prior = json.loads(progress.read_text())
        if prior["ids"] != ids or prior["encoder"] != WEIGHTS:
            raise ValueError("Incompatible speech feature cache")
        floor = prior["processed"]
    else:
        floor = 0
    out = np.lib.format.open_memmap(target, mode="r+" if floor else "w+", dtype=np.float16, shape=(frame_count, 512))
    start = time.perf_counter()
    offset = sum(4 * r["n_ticks"] for r in rows[:floor])
    stem.to(device)
    last = floor
    for i in range(floor, len(rows), batch):
        chunk = rows[i:i + batch]
        waves = [torch.from_numpy(_load_audio_16k(Path(r["path"]))[: r["n_ticks"] * 1280]) for r in chunk]
        x = torch.nn.utils.rnn.pad_sequence(waves, batch_first=True).to(device)
        hidden, _ = stem.features(x)
        compact = torch.cat([z[:4 * r["n_ticks"]] for z, r in zip(hidden, chunk, strict=True)]).cpu().numpy()
        if not np.isfinite(compact).all():
            raise ValueError("Nonfinite speech features")
        out[offset:offset + len(compact)] = compact
        offset += len(compact)
        stop = i + len(chunk)
        if stop - last >= 240 or stop == len(rows):
            out.flush()
            temp = progress.with_suffix(".tmp")
            temp.write_text(json.dumps({"ids": ids, "processed": stop, "encoder": WEIGHTS}))
            temp.replace(progress)
            print(stop, len(rows), "seconds", round(time.perf_counter() - start, 2), flush=True)
            last = stop
    stem.cpu()
    return out


def fit_projection(features, rows, stem, dim):
    train = np.repeat([r["split"] == "train" for r in rows], [r["n_ticks"] * 4 for r in rows])
    train_ids = np.flatnonzero(train)
    subset = np.random.default_rng(17).choice(train_ids, min(len(train_ids), 65536), replace=False)
    x = features[np.sort(subset)].astype(np.float32)
    center = x.mean(0)
    x -= center
    values, vectors = np.linalg.eigh(x.T @ x / len(x))
    print("retained variance", float(values[-dim:].sum() / values.sum()), flush=True)
    matrix = (vectors[:, -dim:] / np.sqrt(values[-dim:].clip(min=1e-6))).T
    stem.projection = torch.nn.Linear(512, dim)
    stem.projection.load_state_dict({"weight": torch.tensor(matrix), "bias": torch.tensor(-matrix @ center)})
    return stem.eval().requires_grad_(False)


def generate(args):
    rows, frames, teacher = aligned()
    indices = [i for i, r in enumerate(rows) if r["split"] != "test"]
    dev = [rows[i] for i in indices]
    stem = original()
    features = encode(dev, stem, args.device, args.out, args.batch)
    fit_projection(features, dev, stem, args.dim)
    torch.save(stem.state_dict(), args.out / "stem.pt")
    all_frames = np.zeros((len(indices), frames.shape[1], frames.shape[2] + args.dim), np.float16)
    pos = 0
    for i, r in enumerate(dev):
        n = r["n_ticks"] * 4
        all_frames[i, :n, :42] = frames[indices[i], :n]
        projected = stem.projection(torch.from_numpy(features[pos:pos + n].astype(np.float32)))
        all_frames[i, :n, 42:] = projected.numpy().clip(-4, 4)
        pos += n
    pack(args.out / "development.npz", dev, all_frames, teacher[indices])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--dim", type=int, default=96)
    parser.add_argument("--out", type=Path, default=WORK / "frontend")
    generate(parser.parse_args())
