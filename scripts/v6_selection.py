import hashlib
import json

import numpy as np


def sample_windows(index, count, fields):
    shards = json.loads(index.read_text())["shards"]
    size = sum(r["examples"] for r in shards)
    if not 1 <= count <= size:
        raise ValueError(f"Expected between 1 and {size} training windows")
    rows = np.sort(np.random.default_rng(17).choice(size, size=count, replace=False))
    start = 0
    for record in shards:
        path = index.parent / record["path"]
        stop = start + record["examples"]
        selected = rows[(rows >= start) & (rows < stop)] - start
        if len(selected):
            if path.resolve().parent != index.parent.resolve():
                raise ValueError("Invalid training shard name")
            with path.open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != record["sha256"]:
                    raise ValueError("Training shard checksum mismatch")
            with np.load(path) as data:
                batch = [data[k] for k in fields]
                if any(len(block) != record["examples"] for block in batch):
                    raise ValueError("Training shard count mismatch")
                yield [block[selected] for block in batch]
        start = stop
