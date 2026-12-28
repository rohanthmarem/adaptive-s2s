import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from adaptive_s2s import word_salience as focus
from scripts import v6_scope_speech as speech
from scripts.v6_cache import cached, digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

FIT = speech.PLAN.with_name("scope_speech_fit.json")


def leave_voice_out(x, n, actors, y):
    if actors.shape != n.shape or actors.dtype.kind not in "iu" or set(actors) != {1, 2, 3, 4}:
        raise ValueError("Missing or unidentified training speakers")
    result = np.empty(len(x), dtype=np.float64)
    for voice in (1, 2, 3, 4):
        rows = actors == voice
        held = np.repeat(rows, n)
        h = focus.fit(x[~held], n[~rows], y[~held])
        result[held] = h(x[held], n[rows])
    return result


def train(x, n, actors, y):
    oof = leave_voice_out(x, n, actors, y)
    scale = focus.calibration(oof, n, y)
    h = focus.fit(x, n, y)
    return {
        "mean": h.mean,
        "sd": h.sd,
        "beta": h.beta,
        "bias": np.array(h.bias),
        "oof": oof,
        "calibration": np.array(list(asdict(scale).values()), dtype=np.float64),
    }


def restore(ledger, width):
    vector = ledger["calibration"]
    if (
        set(ledger) != {"mean", "sd", "beta", "bias", "calibration", "oof"}
        or any(ledger[k].shape != (2 * width,) for k in ("mean", "sd", "beta"))
        or ledger["bias"].shape != ()
        or ledger["oof"].ndim != 1
        or not all(np.isfinite(v).all() for v in ledger.values())
        or vector.shape != (6,)
        or (ledger["sd"] <= 0).any()
        or vector[0] not in np.arange(401) / 20
        or vector[1] <= 0
        or vector[2] < 0
        or not 0 <= vector[3] <= 1
        or not 0 <= vector[4] <= 1
    ):
        raise ValueError("Inconsistent word readout")
    h = focus.WordHead(ledger["mean"], ledger["sd"], ledger["beta"], float(ledger["bias"]))
    return h, float(vector[0])


def predict(ledger, x, n, valid):
    if n.shape != valid.shape or valid.dtype != bool:
        raise ValueError("Missing clip validity")
    h, scale = restore(ledger, x.shape[1])
    result = h.cues(x, n, scale)
    result[~np.repeat(valid, n)] = 0.0
    return result


def load(path, meta):
    if path.is_symlink() or not cached(path, meta):
        raise ValueError("Invalid word model receipt")
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def model(arm):
    if arm not in speech.ARMS:
        raise ValueError("Unknown word model")
    path = speech.HOME / "heads" / (arm + ".npz")
    files = [
        Path(__file__),
        Path(focus.__file__),
        speech.PLAN,
        Path(speech.__file__),
        speech.path("probe", "base"),
    ]
    if arm in speech.LAYERS:
        files.append(speech.path("probe", arm))
    return path, {"model": arm, "files": {f.as_posix(): digest(f) for f in files}}


def measurements(part, arm):
    common = speech.read(part, "base")
    taps = speech.read(part, arm)["features"] if arm in speech.LAYERS else None
    return speech.design(common, arm, taps), common["counts"], common["valid"]


def verified(arm):
    lock = committed(FIT)
    path, meta = model(arm)
    if lock["heads"][arm]["digest"] != digest(path) or lock["heads"][arm]["source"] != meta:
        raise ValueError("Unsealed word model")
    return load(path, meta)


def run(mode):
    _, actors, y = speech.training()
    result = {"plan": digest(speech.PLAN), "heads": {}}
    for arm in speech.ARMS:
        path, meta = model(arm)
        x, n, valid = measurements("probe", arm)
        if not valid.all():
            raise ValueError("Incomplete direct timing in training speech")
        fresh = train(x, n, actors, y)
        if mode == "fit" and not path.exists():
            save(path, meta, fresh)
        data = load(path, meta)
        if set(data) != set(fresh) or any(not np.array_equal(data[k], v) for k, v in fresh.items()):
            raise ValueError("Different calibration or final readout")
        restore(data, x.shape[1])
        scale = focus.calibration(data["oof"], n, y)
        result["heads"][arm] = {
            "digest": digest(path),
            "source": meta,
            "width": x.shape[1],
            "calibration": asdict(scale),
        }
        print(
            arm,
            len(x),
            x.shape[1],
            scale.count,
            round(scale.top, 4),
            round(scale.nll, 4),
            scale.temperature,
            flush=True,
        )
    if mode == "fit":
        write_once(FIT, result)
    elif committed(FIT) != result:
        raise ValueError("Word readout replay failed")
    print(mode, digest(FIT))


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["fit", "verify"])
    run(parser.parse_args().mode)
