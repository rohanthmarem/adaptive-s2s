import hashlib
import io
from itertools import batched
from time import monotonic

import numpy as np

from policy_iud import read, save, sha, stamp
from policy_iud.audio import recordings
from policy_iud.protocol import CHUNK, LOCK, OUT


def panel():
    return tuple(batched(recordings(), CHUNK))


def identity(batch):
    return np.array([record["id"] for record in batch])


def package(path, **arrays):
    if any(np.asarray(a).dtype.hasobject for a in arrays.values()):
        raise ValueError("Object arrays cannot be archived")
    stream = io.BytesIO()
    np.savez(stream, **arrays)
    content = stream.getvalue()
    checksum = hashlib.sha256(content).hexdigest()
    if path.exists():
        if sha(path) != checksum:
            raise ValueError("Refusing to replace previous capture")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".partial")
        with tmp.open("wb") as f:
            f.write(content)
        tmp.replace(path)
    return checksum


def block_path(stage, i):
    return OUT / stage / f"{i:03}.npz"


def validate(path, signature):
    if sha(path) != signature:
        raise ValueError("Changed cached block")


def read_block(stage, i, batch):
    path = block_path(stage, i)
    meta = read(path.with_suffix(".json"))
    if meta["input"] != stamp([sha(LOCK), stage, i, batch]):
        raise ValueError("Wrong stage or wave order")
    validate(path, meta["sha256"])
    return np.load(path, allow_pickle=False)


def ready(stage, i, batch):
    path = block_path(stage, i)
    if not path.with_suffix(".json").exists():
        return False
    with read_block(stage, i, batch) as source:
        if not np.array_equal(source["id"], identity(batch)):
            raise ValueError("Out-of-order block")
    return True


def store(stage, i, batch, arrays):
    path = block_path(stage, i)
    value = package(path, id=identity(batch), **arrays)
    save(path.with_suffix(".json"), {"input": stamp([sha(LOCK), stage, i, batch]), "sha256": value})


def prefix(stage):
    groups = panel()
    complete = [ready(stage, i, batch) for i, batch in enumerate(groups)]
    if complete != sorted(complete, reverse=True):
        raise ValueError("Non-contiguous stage prefix")
    return sum(complete)


def completed(stage):
    groups = panel()
    if prefix(stage) != len(groups):
        raise ValueError("Incomplete stage")
    return stamp([sha(block_path(stage, i).with_suffix(".json")) for i in range(len(groups))])


def collect(stage, compute):
    groups = panel()
    first = prefix(stage)
    start = monotonic()
    for i, batch in enumerate(groups[first:], first):
        store(stage, i, batch, compute(i, batch))
        done = i + 1
        if done == first + 1 or done % 5 == 0 or done == len(groups):
            elapsed = monotonic() - start
            eta = elapsed * (len(groups) - done) / (done - first)
            print(stage, done, len(groups), "elapsed", round(elapsed, 1), "remaining", round(eta, 1), flush=True)
    print("complete", stage, completed(stage), flush=True)
