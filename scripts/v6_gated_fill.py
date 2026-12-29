import argparse
from contextlib import contextmanager
from time import monotonic as clock

import numpy as np
import torch

from scripts import v6_gated_pool as pool
from scripts.v6_cache import cached, digest, save
from scripts.v6_rav_ratings_data import committed


def history():
    ref = pool.audio.src
    record = committed(ref.LOCK)
    meta = record["inputs"]
    if (
        any(meta[k] != v for k, v in ref.split_metadata().items())
        or not cached(ref.TRAIN, meta)
        or digest(ref.TRAIN) != record["sha"]
    ):
        raise ValueError("Unverified development metadata")
    with np.load(ref.TRAIN, allow_pickle=False) as raw:
        return {k: raw[k] for k in ("ticks", "train")}


@contextmanager
def groups():
    rows, _, _ = pool.source.selection()
    dev = pool.source.indices(rows, pool.DEV)
    read = pool.source.pcm_reader(rows)
    old = history()
    names = [rows[i]["id"] for i in dev]
    counts = np.asarray([rows[i]["n_ticks"] for i in dev], np.int64)
    if names != pool.committed_order() or not np.array_equal(old["ticks"][: len(dev)], counts):
        raise ValueError("Development ordering mismatch")

    def original(first, end):
        return [read(i) for i in dev[first:end]]

    with pool.audio.italy.archive() as z:
        yield [(names, counts, original), pool.audio.italian_data(z, old, len(dev))]


def materialize(path, marker, branch, models, audio, counts):
    frontend, context = models
    frames = pool.audio.convolve(audio, counts, frontend, "cpu", pool.LIMITS["batch"])
    expected = pool.encode(context, frames, counts, branch)
    pool.validate(expected, branch, len(counts))
    save(path, marker, expected)
    values = pool.audio.block(path, marker, False)
    pool.validate(values, branch, len(counts))
    if any(not np.array_equal(v, values[k]) for k, v in expected.items()):
        raise ValueError("Changed pooled features")


def run(branch, seconds, limit=None):
    if branch not in pool.TAPS or seconds <= 0 or (limit is not None and limit <= 0):
        raise ValueError("Invalid bounded development request")
    started = clock()
    pool.require(pool.DEV, True)
    pool.protocol()
    meta = pool.stamp(pool.DEV, branch)
    models = None
    offset = written = 0
    size = pool.LIMITS["samples"]
    with groups() as source:
        for group, (names, ticks, load) in enumerate(source):
            if len(names) != len(ticks) or len(set(names)) != len(names):
                raise ValueError("Duplicate or missing recordings")
            for first in range(0, len(names), size):
                end = min(len(names), first + size)
                counts = pool.audio.valid_ticks(ticks[first:end])
                marker = meta | {
                    "rows": pool.audio.italy.key(names[first:end]),
                    "ticks": counts.tolist(),
                    "group": group,
                    "offset": offset,
                }
                path = pool.ROOT / pool.DEV / branch / f"{offset:05d}.npz"
                previous = pool.audio.block(path, marker, True)
                if previous is not None:
                    pool.validate(previous, branch, end - first)
                else:
                    if clock() - started >= seconds or (limit is not None and written >= limit):
                        print("Paused", branch, offset, flush=True)
                        return offset
                    if models is None:
                        print("Verified prefix", branch, offset, flush=True)
                        models = pool.model_for(branch)
                    materialize(path, marker, branch, models, load(first, end), counts)
                    written += 1
                    print(
                        pool.DEV,
                        branch,
                        offset + end - first,
                        round(clock() - started, 2),
                        flush=True,
                    )
                offset += end - first
    if pool.stamp(pool.DEV, branch) != meta:
        raise ValueError("Listening sources changed")
    print("Complete", pool.DEV, branch, offset, written, flush=True)
    return offset


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("branch", choices=list(pool.TAPS))
    cli.add_argument("--seconds", type=int, required=True)
    options = cli.parse_args()
    torch.set_num_threads(1)
    run(options.branch, options.seconds)
