import argparse
import time
from pathlib import Path

import numpy as np

from scripts import v6_detroit as data
from scripts import v6_detroit_cache as cache
from scripts.v6_cache import cached, digest, save

LOCK = data.PLAN.with_name("detroit_predictions.json")
ROOT = data.ROOT / "predictions"
DELAY = 63


def prediction(name, record, key, entry):
    cache_file, source = cache.files(key, entry, cache.ROOT)
    if not cached(cache_file, source):
        raise ValueError("Unknown Detroit acoustic features")
    return ROOT / name / (key + ".npz"), {
        "arm": name,
        "head": record["sha"],
        "model": record["encoder"],
        "frames": digest(cache_file),
        "script": digest(Path(__file__)),
        "plan": digest(data.PLAN),
        "ticks": entry["samples"] // 1280,
    }


def read(path, meta):
    if not cached(path, meta):
        raise ValueError("Unverified predictions")
    with np.load(path) as contents:
        p = contents["scores"]
    if (
        p.shape != (meta["ticks"], 2)
        or p.dtype != np.float32
        or not np.isfinite(p).all()
        or p.min() < 0
        or p.max() > 1
    ):
        raise ValueError("Invalid event predictions")
    return p


def capture(name, seconds=0):
    from scripts import v6_detroit_train as train

    head, selection = train.selection(name)
    model, sha = cache.restore(name)
    if selection["encoder"] != sha:
        raise ValueError("Wrong model for detector")
    rows = data.recordings()
    start = time.monotonic()
    for i, (key, entry) in enumerate(rows.items(), 1):
        if seconds > 0 and time.monotonic() - start >= seconds:
            print("resume", name, i - 1, len(rows), flush=True)
            return
        path, meta = prediction(name, selection, key, entry)
        if not cached(path, meta):
            if LOCK.exists():
                raise ValueError("Cannot replace frozen predictions")
            frames, _ = cache.load_frames(key, entry)
            scores = train.fit.probabilities(head, cache.encode(model, frames))
            save(path, meta, {"scores": scores})
        read(path, meta)
        print(name, i, len(rows), round(time.monotonic() - start, 2), flush=True)


def receipts():
    from scripts import v6_detroit_train as train

    recordings = data.recordings()
    result = {}
    for name in data.SPEC["models"]:
        _, selection = train.selected(name)
        hashes = []
        for key, entry in recordings.items():
            path, meta = prediction(name, selection, key, entry)
            read(path, meta)
            hashes.append(digest(path))
        result[name] = hashes
    return {
        "fit": digest(train.LOCK),
        "plan": digest(data.PLAN),
        "audio": digest(data.ROOT / "audio.json"),
        "predict": digest(Path(__file__)),
        "score": digest(Path(__file__).with_name("v6_detroit_score.py")),
        "ticks": sum(r["samples"] // 1280 for r in recordings.values()),
        "inputs": len(recordings),
        "outputs": result,
    }


def line_values(p, intervals, energy):
    if (
        intervals.ndim != 2
        or intervals.shape[1] != 2
        or not np.issubdtype(intervals.dtype, np.integer)
        or p.shape != (len(energy), 2)
        or np.any(intervals[:, 0] < 0)
        or np.any(intervals[:, 1] + data.LAG > len(p))
        or np.any(np.diff(intervals, axis=1) <= data.LAG)
    ):
        raise ValueError("Invalid line boundaries")

    def maxima(probabilities, extension):
        return np.array(
            [
                probabilities[a + data.LAG : b + extension].max(axis=0)[::-1]
                for a, b in intervals
            ]
        )

    return {
        "aligned": maxima(p, data.LAG),
        "on_time": maxima(p, 0),
        "shift_5s": maxima(np.roll(p, DELAY, axis=0), data.LAG),
        "rms": np.array([np.sqrt(energy[a:b].mean()) for a, b in intervals]),
        "duration": intervals[:, 1] - intervals[:, 0],
    }


if __name__ == "__main__":
    import torch

    from scripts import v6_detroit_train as training

    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=["freeze", *data.SPEC["models"]])
    parser.add_argument("--seconds", type=float, default=0.0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    training.verify()
    if args.name == "freeze":
        result = receipts()
        training.scoring.write_once(LOCK, result)
        print(result["inputs"], result["ticks"], digest(LOCK))
    else:
        capture(args.name, args.seconds)
