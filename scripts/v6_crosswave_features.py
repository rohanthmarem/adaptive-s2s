from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import numpy as np

from scripts import v6_crosswave_check as proof
from scripts.v6_cache import cached, digest, save
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import META, committed, write_once

PLAN = proof.PLAN
CHECK = proof.CHECK
ROOT = proof.ROOT
INPUTS = PLAN.with_name("crosswave_inputs.json")
WF = PLAN.with_name("wf_inputs.json")
SPLIT = PLAN.with_name("chunk_inputs.json")
SOURCES = (
    PLAN,
    CHECK,
    proof.STEM,
    WF,
    SPLIT,
    Path("scripts/v6_crosswave_features.py"),
    Path("scripts/v6_crosswave_check.py"),
    Path("scripts/v6_gated_features.py"),
    Path("scripts/v6_chunk_features.py"),
    Path("scripts/train_causal_v4.py"),
    Path("scripts/v6_reference_vectors.py"),
    Path("scripts/v6_cache.py"),
    *(Path("src/adaptive_s2s") / (name + ".py") for name in proof.SOURCE),
)


def packet(filename):
    if not re.fullmatch(r"features_0(?:[0-3][0-9]|4[0-7])\.npz", filename):
        raise ValueError("Unknown training archive")
    path = ROOT / "features" / filename
    if path.resolve() != path.absolute():
        raise ValueError("Expected local training archive")
    return path


def training(rows):
    seen = set()
    actors = {}
    result = []
    for i, row in enumerate(rows):
        actor = row["corpus"], row["speaker"]
        f = row["fold"]
        n = row["n_ticks"]
        if (
            actor[0] not in ("cremad", "ravdess")
            or not actor[1]
            or row["id"] in seen
            or type(f) is not int
            or not -1 <= f <= 4
            or actors.setdefault(actor, f) != f
            or type(n) is not int
            or not 1 <= n <= 64
        ):
            raise ValueError("Invalid clip, actor overlap or bad partition")
        seen.add(row["id"])
        if 0 <= f < 4:
            result.append(i)
    return result


def groups(ticks, limit=4096):
    if not len(ticks):
        raise ValueError("Empty training inventory")
    start = total = 0
    for i, n in enumerate(ticks):
        if type(n) is not int or not 1 <= n <= min(limit, 64):
            raise ValueError("Invalid tick count")
        if total + n > limit:
            yield start, i
            start = i
            total = 0
        total += n
    yield start, len(ticks)


def validate(path, ticks):
    counts = np.asarray(ticks, dtype=np.int64) * 4
    with ZipFile(path) as z:
        info = z.infolist()
        if (
            sorted(x.filename for x in info) != ["frames.npy", "lengths.npy"]
            or any(x.compress_type != ZIP_STORED for x in info)
            or path.stat().st_size > 17 * 2**20
        ):
            raise ValueError("Unexpected public stem archive")
    with np.load(path, allow_pickle=False) as data:
        x, lengths = data["frames"], data["lengths"]
        if (
            lengths.dtype != np.int64
            or not np.array_equal(lengths, counts)
            or x.dtype != np.float16
            or x.shape != (int(counts.sum()), 512)
            or not np.isfinite(x).all()
        ):
            raise ValueError("Incomplete features or changed order")
    return digest(path)


def part(path, meta, ticks, builder, replay=False):
    if path.exists() or path.with_suffix(".json").exists():
        if not cached(path, meta):
            raise ValueError("Changed source or stem archive")
    elif builder is None or replay:
        raise ValueError("Missing training archive")
    else:
        x = builder()
        if x.dtype != np.float16 or x.shape != (4 * sum(ticks), 512):
            raise ValueError("Invalid convolution frames")
        save(
            path, meta, {"frames": x, "lengths": 4 * np.asarray(ticks, dtype=np.int64)}
        )
    checksum = validate(path, ticks)
    if replay:
        x = builder()
        with np.load(path, allow_pickle=False) as z:
            if x.dtype != np.float16 or not np.array_equal(
                z["frames"].view("u2"), x.view("u2")
            ):
                raise ValueError("Different convolution frames on replay")
    return checksum


def inventory():
    cfg = proof.specification()
    pins = {str(p): sha(p) for p in SOURCES}
    base = committed(WF)
    split = digest(META)
    if (
        any(pins[str(p)] != cfg["pins"][p.name] for p in (WF, SPLIT))
        or split != base["split"]
        or split != committed(SPLIT)["split"]
    ):
        raise ValueError("Changed clip manifest")
    rows = json.loads(META.read_bytes())
    ids = training(rows)
    ticks = [rows[i]["n_ticks"] for i in ids]
    target = cfg["data"]
    if (
        len(rows) != 8882
        or len(ids) != target["n"]
        or sum(ticks) != target["ticks"]
        or Counter(rows[i]["corpus"] for i in ids) != target["counts"]
        or len({(rows[i]["corpus"], rows[i]["speaker"]) for i in ids})
        != target["speakers"]
        or (base["n"], base["frames"], base["width"], base["dtype"])
        != (len(ids), 4 * sum(ticks), 512, "float16")
        or set(base["packs"]) != {f"features_{j:03}.npz" for j in range(48)}
    ):
        raise ValueError("Different training set")
    return pins, split, rows, ids, ticks


def convolve(waves, ticks, model):
    import torch

    if len(waves) != len(ticks) or not len(ticks) or min(ticks) < 1:
        raise ValueError("No complete recordings")
    out = np.empty((4 * int(sum(ticks)), 512), np.float16)
    start = 0
    with torch.inference_mode():
        for pcm, size in zip(waves, ticks, strict=True):
            if (
                pcm.shape != (1280 * size,)
                or pcm.dtype != np.float32
                or not np.isfinite(pcm).all()
            ):
                raise ValueError("Incorrect waveform for declared ticks")
            state = None
            for chunk in torch.from_numpy(pcm)[None].split(16 * 1280, dim=1):
                frames, state = model.features(chunk, state)
                n = chunk.size(1) // 320
                if frames.shape != (1, n, 512) or frames.dtype != torch.float32:
                    raise ValueError("Unexpected XLS-R convolution shape")
                out[start : start + n] = frames[0].numpy()
                start += n
    if start != len(out) or not np.isfinite(out).all():
        raise ValueError("Incomplete or non-finite convolution")
    return out


def encoder(folder, rows, ids, ticks):
    import torch

    from adaptive_s2s.crosswave import Stem
    from scripts import v6_gated_features as wf

    torch.set_num_threads(1)
    with torch.device("meta"):
        model = Stem()
    with np.load(folder / "stem.npz", allow_pickle=False) as data:
        state = {name: torch.from_numpy(data[name]) for name in data.files}
    model.load_state_dict(state, strict=True, assign=True)
    model.requires_grad_(False).eval()
    read = wf.pcm_reader(rows)

    def run(a, b):
        waves = [read(i) for i in ids[a:b]]
        return convolve(waves, np.asarray(ticks[a:b], dtype=np.int64), model)

    return run


def build(mode, seconds):
    start = time.monotonic()
    folder = proof.verify(CHECK)
    pins, split, rows, ids, ticks = inventory()
    chunks = list(groups(ticks))
    if len(chunks) != 48:
        raise ValueError("Unexpected part count")
    sealed = None if mode == "prepare" else committed(INPUTS)
    if mode == "prepare" and INPUTS.exists():
        raise ValueError("Training inputs already sealed")
    run = encoder(folder, rows, ids, ticks) if mode in {"prepare", "replay"} else None
    outputs = {}
    for i, (a, b) in enumerate(chunks):
        if run is not None and time.monotonic() - start >= seconds:
            raise TimeoutError(f"Stopped at shard {i} before sealing")
        path = packet(f"features_{i:03}.npz")
        meta = {"source": pins, "range": [a, b], "split": split}

        def convolve(begin=a, end=b):
            return run(begin, end)

        outputs[path.name] = part(
            path,
            meta,
            ticks[a:b],
            convolve if run is not None else None,
            mode == "replay",
        )
        if run is not None and (i % 4 == 0 or i == len(chunks) - 1):
            print(i + 1, len(chunks), b, round(time.monotonic() - start, 2), flush=True)
    value = {
        "n": len(ids),
        "frames": 4 * sum(ticks),
        "split": split,
        "pins": pins,
        "packs": outputs,
        "width": 512,
        "dtype": "float16",
    }
    if sealed is None:
        write_once(INPUTS, value)
    elif value != sealed:
        raise ValueError("Mismatched training inputs")
    return value


def frozen():
    return build("verify", None)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["prepare", "verify", "replay"])
    cli.add_argument("--seconds", type=int, default=900)
    args = cli.parse_args()
    result = build(args.mode, args.seconds)
    print(
        args.mode, result["n"], result["frames"], len(result["packs"]), digest(INPUTS)
    )


if __name__ == "__main__":
    main()
