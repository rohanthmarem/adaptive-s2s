import argparse
import hashlib
import io
import json
import sqlite3
from itertools import batched
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from scripts.v6_cache import cached, digest, save
from scripts.v6_nv_index import CFG, DATABASE, ROOT, WORK, build

QUERY = "select clip,recording,seen,signature,v,a,d from clips where phase=? order by rowid"


def signal(db, clip, signature):
    data = db.execute("select flac from audio where clip=?", (clip,)).fetchone()[0]
    if hashlib.sha256(data).hexdigest() != signature:
        raise ValueError("Wrong audio digest")
    audio, rate = sf.read(io.BytesIO(data), dtype="float32")
    if rate != CFG["sample_rate"]:
        audio = soxr.resample(audio, rate, CFG["sample_rate"])
    n = len(audio) // CFG["clock"]
    if not n:
        raise ValueError("Incomplete tick")
    return audio[:n * CFG["clock"]]


def chunk(db, entries, extract, path, meta):
    key = hashlib.sha256(json.dumps(entries, allow_nan=False).encode()).hexdigest()
    receipt = {**meta, "rows": key}
    if not cached(path, receipt):
        frames, durations, targets, groups, prior = [], [], [], [], []
        for clip, group, seen, sha, *values in entries:
            audio = signal(db, clip, sha)
            h = extract(audio)[0]
            ticks = len(audio) // CFG["clock"]
            if h.shape != (ticks * 4, 42):
                raise ValueError("Wrong acoustic clock")
            frames.append(h.astype(np.float16))
            durations.append(ticks)
            targets.append(values)
            groups.append(int(group.split("_")[-1]))
            prior.append(seen)
        save(path, receipt, {
            "ticks": np.array(durations, np.int32),
            "x": np.concatenate(frames),
            "values": np.array(targets, np.float32),
            "groups": np.array(groups, np.int32),
            "seen": np.array(prior, bool),
        })
    with np.load(path) as z:
        ticks = int(z["ticks"].sum())
    return {"name": path.name, "clips": len(entries), "ticks": ticks, "sha": digest(path)}


def run(phases, limit=None):
    from adaptive_s2s.causal_prosody import extract_causal_frames

    source = build()
    meta = {
        "index": digest(WORK / "index.json"),
        "prepare": digest(Path(__file__)),
        "acoustic": digest(ROOT / "src/adaptive_s2s/causal_prosody.py"),
        "delivery": digest(ROOT / "src/adaptive_s2s/delivery_model.py"),
    }
    db = sqlite3.connect(DATABASE.as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        work = 0
        for phase in phases:
            output = WORK / "packs" / phase
            records = []
            for index, entries in enumerate(batched(db.execute(QUERY, (phase,)), CFG["size_per_shard"])):
                name = output / f"{phase}_{index:03}.npz"
                if limit is not None and work >= limit and not name.exists():
                    return
                fresh = not name.exists()
                records.append(chunk(db, entries, extract_causal_frames, name, meta))
                if fresh:
                    work += 1
                    print(phase, index, records[-1]["clips"], records[-1]["ticks"], flush=True)
            if sum(r["clips"] for r in records) != source["partitions"][phase]["clips"]:
                raise ValueError("Incomplete partition")
            info = {"inputs": meta, "phase": phase, "shards": records}
            temp = output / "index.tmp"
            temp.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
            temp.replace(output / "index.json")
            print(phase, len(records), "shards complete", flush=True)
    finally:
        db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phases", nargs="+", choices=("train", "dev", "hold"), default=["train", "dev"])
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    run(args.phases, args.limit)
