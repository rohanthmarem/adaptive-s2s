import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from scripts import v6_detroit as data
from scripts.v6_cache import cached, digest, save

ROOT = data.ROOT
HIDDEN = ROOT / "ami"
NEW = [arm for arm in data.SPEC["models"] if arm not in data.SPEC["training"]["replay"]]
SCRIPT = Path(__file__)


def files(key, entry, root):
    return root / "causal" / f"{key}.npz", {
        "record": entry,
        "source": digest(SCRIPT),
        "plan": digest(data.PLAN),
    }


def prepare(key, entry, extract, root=ROOT):
    path, meta = files(key, entry, root)
    if cached(path, meta):
        return False
    audio = root / entry["path"]
    ticks = entry["samples"] // 1280
    energy = []
    with sf.SoundFile(audio) as handle:
        if (
            handle.samplerate != 16000
            or handle.channels != 1
            or handle.frames != entry["samples"]
            or not ticks
        ):
            raise ValueError("Expected the indexed mono audio")
        for block in handle.blocks(1280 * 64, frames=ticks * 1280, dtype="float64"):
            energy.append(np.square(block.reshape(-1, 1280)).mean(axis=1))
    frames = extract(audio)[: ticks * 4]
    if frames.shape != (ticks * 4, 42) or frames.dtype != np.float16:
        raise ValueError("Invalid causal feature clock")
    save(path, meta, {"frames": frames, "energy": np.concatenate(energy)})
    return True


def load_frames(key, entry, root=ROOT):
    path, meta = files(key, entry, root)
    if not cached(path, meta):
        raise ValueError(f"Missing or stale Detroit cache {key}")
    ticks = entry["samples"] // 1280
    with np.load(path) as contents:
        frames, power = contents["frames"], contents["energy"]
    if (
        frames.shape != (ticks * 4, 42)
        or frames.dtype != np.float16
        or power.shape != (ticks,)
        or not np.isfinite(power).all()
        or np.any(power < 0)
    ):
        raise ValueError("Changed Detroit feature layout")
    return frames, power


class Shared:
    def __init__(self, source):
        self.source = source

    def encode(self, x):
        (a, b), state = self.source.encode(x)
        if a is not b:
            raise ValueError("Multiple paths supplied to single-path comparison")
        return a, state


def restore(name):
    from scripts import v6_continuous_data as ami
    from scripts import v6_transfer_data as transfer

    ami.verify()
    if name in ami.MODELS:
        return ami.backbone(name), ami.MODELS[name]["sha"]
    if name not in NEW:
        raise ValueError("Unknown encoder")
    transfer.require_inputs()
    source, sha = transfer.restore(name)
    return Shared(source), sha


def encode(model, frames):
    import torch

    from adaptive_s2s.continuous_events import blocked_encode

    if (
        frames.ndim != 2
        or frames.shape[1] != 42
        or not np.isfinite(frames).all()
        or len(frames) % 4
    ):
        raise ValueError("Invalid causal frames")
    h = (
        blocked_encode(
            model,
            torch.from_numpy(frames).float(),
            step=data.TIMING["stride_ticks"],
            prior=data.TIMING["prior_ticks"],
        )
        .half()
        .numpy()
    )
    if h.ndim != 2 or len(h) != len(frames) // 4 or not np.isfinite(h).all():
        raise ValueError("Invalid encoder output")
    return h


def ami_files(name, row, sha, root):
    if name not in NEW:
        raise ValueError("Use the original cached control")
    frames = Path(row["folder"]) / "causal" / (row["meeting"] + ".npy")
    dest = root / name / frames.name
    return (
        frames,
        dest,
        {
            "encoder": sha,
            "plan": digest(data.PLAN),
            "inputs": digest(frames),
            "ticks": row["ticks"],
            "script": digest(SCRIPT),
        },
    )


def cache_hidden(name, row, model, sha, root=HIDDEN):
    source, path, meta = ami_files(name, row, sha, root)
    if cached(path, meta):
        return False
    frames = np.load(source)
    if len(frames) != row["ticks"] * 4:
        raise ValueError("Wrong AMI tick count")
    hidden = encode(model, frames)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.save(stream, hidden, allow_pickle=False)
    tmp.replace(path)
    tmp.write_text(
        json.dumps({"inputs": meta, "sha": digest(path)}, sort_keys=True) + "\n"
    )
    tmp.replace(path.with_suffix(".json"))
    return True


def load_hidden(name, row, sha, root=HIDDEN):
    _, path, meta = ami_files(name, row, sha, root)
    if not cached(path, meta):
        raise ValueError(f"Missing or stale AMI cache {path}")
    hidden = np.load(path, mmap_mode="c")
    if hidden.ndim != 2 or len(hidden) != row["ticks"] or hidden.dtype != np.float16:
        raise ValueError("Changed AMI cache layout")
    return hidden


def main():
    import torch

    from scripts.v6_continuous_data import sessions
    from scripts.v6_ssl_cache import acoustic

    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["frames", *NEW])
    parser.add_argument("--seconds", type=float, default=0.0)
    args = parser.parse_args()
    data.require_inputs()
    torch.set_num_threads(1)
    start = time.monotonic()
    if args.stage == "frames":
        samples = list(data.recordings().items())
    else:
        model, sha = restore(args.stage)
        samples = sessions("train") + sessions("validation")
    for i, record in enumerate(samples, 1):
        if args.seconds > 0 and time.monotonic() - start > args.seconds:
            print("resume", i - 1, len(samples), flush=True)
            return
        changed = (
            prepare(*record, acoustic)
            if args.stage == "frames"
            else cache_hidden(args.stage, record, model, sha)
        )
        if changed or i == len(samples):
            print(
                args.stage,
                i,
                len(samples),
                round(time.monotonic() - start, 2),
                flush=True,
            )


if __name__ == "__main__":
    main()
