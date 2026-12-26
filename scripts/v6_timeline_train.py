import argparse
import json
from pathlib import Path

import numpy as np
from train_v6 import digest
from v6_boundaries import WORK
from v6_local_events import CONFIG, EVENTS, LAGS, prepare
from v6_local_events import PROTOCOL as EVENT_SPEC
from v6_pause_probe import Pauses
from v6_ssl_cache import quantize
from v6_turns import HISTORY, SPEC, inputs

from adaptive_s2s.acoustic_tokens import LOCAL_EVENTS


def training_pauses(data, folder):
    n = len(data.rows)
    labels = np.array([r["shift"] for r in data.rows], dtype=np.int8)
    lengths = np.minimum(HISTORY, [r["stop"] for r in data.rows])
    x = np.zeros((n, HISTORY * 4, 42), dtype=np.int8)
    i = 0
    for _, stops, path in inputs(folder, data):
        with np.load(path) as panel:
            frames = quantize(panel["frames"])
        cursor = 0
        for stop in stops:
            size = 4 * min(stop, HISTORY)
            if lengths[i] * 4 != size or stop != data.rows[i]["stop"]:
                raise ValueError("Unexpected pause ordering")
            x[i, :size] = frames[cursor:cursor + size]
            cursor += size
            i += 1
        if cursor != len(frames):
            raise ValueError("Unexpected pause lengths")
    if i != n:
        raise ValueError("Missing training turns")
    return {"turns": x, "lengths": lengths, "shift": labels}


def build(out):
    if tuple(EVENTS) != LOCAL_EVENTS or LAGS != [0, 2]:
        raise ValueError("Event schema or delays changed")
    train = Pauses(WORK, "train")
    frames, events, teams = prepare("train")
    start = CONFIG["burn_in"]
    y = events[:, start:events.shape[1] - max(LAGS)]
    if set(teams) != {r["team"] for r in train.rows}:
        raise ValueError("Unexpected training teams")
    data = training_pauses(train, WORK / "turn")
    out.parent.mkdir(exist_ok=True, parents=True)
    tmp = out.with_suffix(".partial.npz")
    np.savez_compressed(tmp, windows=quantize(frames), events=y, split="train", lag=2, burn_in=start,
                        event_protocol=digest(EVENT_SPEC), turn_protocol=digest(SPEC), pauses=train.sha, **data)
    tmp.replace(out)
    print(json.dumps({
        "sha": digest(out), "bytes": out.stat().st_size, "windows": len(y), "teams": len(set(teams)),
        "events": dict(zip(EVENTS, (y == 1).sum((0, 1)).tolist(), strict=True)),
        "shifts": int(data["shift"].sum()), "pauses": len(train.rows),
    }, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("out/encoder_v6/timeline.npz"))
    build(p.parse_args().out)
