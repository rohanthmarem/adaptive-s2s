import argparse
import hashlib
import io
import json
import time
from itertools import product
from pathlib import Path
from typing import NamedTuple
from zipfile import ZipFile

import numpy as np
import soundfile as sf

from scripts import v6_language_data as data
from scripts import v6_language_features as features
from scripts.v6_cache import cached, digest, save
from scripts.v6_prosem import committed, write_json

ROOT = data.ROOT / "cafe"
WAVS = ROOT / "CaFE_48k.zip"
PLAN = data.PLAN.with_name("cafe_plan.json")
INPUTS = PLAN.with_name("cafe_inputs.json")
SPEC = json.loads(PLAN.read_bytes())
SOURCE = SPEC["source"]
RANK = SPEC["rank"]
LABELS = tuple(SOURCE["labels"])
METHODS = tuple(SPEC["audio"]["methods"])


class Reading(NamedTuple):
    actor: int
    script: int
    emotion: str
    level: int

    @property
    def file(self):
        name = SOURCE["labels"][self.emotion] + "/"
        if self.emotion != "N":
            name += SOURCE["strength"][str(self.level)] + "/"
        return name + f"{self.actor:02}-{self.emotion}-{self.level}-{self.script}.wav"


def design():
    return [
        Reading(a, s, e, v)
        for a in range(1, SOURCE["actors"] + 1)
        for s in range(1, SOURCE["sentences"] + 1)
        for e in LABELS
        for v in ([SOURCE["neutral_level"]] if e == "N" else [1, 2])
    ]


def inventory(names):
    found = sorted(p for p in names if p.lower().endswith(".wav"))
    if len(found) != SOURCE["clips"] or found != sorted(r.file for r in design()):
        raise ValueError("Missing, duplicated or unknown CaFE recording")


def pairs():
    rows = design()
    indices = {row: i for i, row in enumerate(rows)}
    first = [i for i, row in enumerate(rows) if row.level == 1 and row.emotion != "N"]
    second = [indices[rows[i]._replace(level=2)] for i in first]
    if len(first) != SOURCE["pairs"]:
        raise ValueError("Incomplete CaFE intensity pairs")
    return np.array(first), np.array(second)


def cuts():
    rows = design()
    left, _ = pairs()
    actors, scripts = np.array([(rows[i].actor, rows[i].script) for i in left]).T
    rng = np.random.default_rng(RANK["seed"])
    by_actor = np.split(rng.permutation(np.unique(actors)), RANK["actor_folds"])
    by_script = np.split(rng.permutation(np.unique(scripts)), RANK["script_folds"])
    for a, s in product(by_actor, by_script):
        x, y = np.isin(actors, a), np.isin(scripts, s)
        train = np.flatnonzero(~x & ~y)
        held = np.flatnonzero(x & y)
        if len(train) != RANK["train_pairs"] or len(held) != RANK["test_pairs"]:
            raise ValueError("CaFE split membership changed")
        yield train, held


def level(wave):
    x = np.asarray(wave, dtype=np.float64)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected finite mono speech")
    rms = np.sqrt(np.mean(x**2))
    if rms < 1e-7:
        raise ValueError("Silent recording")
    return (x * (SPEC["audio"]["level_rms"] / rms)).astype(np.float32)


def recordings(method):
    if method not in METHODS:
        raise ValueError("Unknown recording condition")
    with ZipFile(WAVS) as z:
        inventory(z.namelist())
        for row in design():
            x, rate = sf.read(io.BytesIO(z.read(row.file)), dtype="float32")
            if rate != SOURCE["input_rate"]:
                raise ValueError("Wrong source rate")
            wave = features.normalize(x, rate)
            yield level(wave) if method == "leveled" else wave


def register():
    if (
        WAVS.stat().st_size != SOURCE["bytes"]
        or digest(WAVS, "md5") != SOURCE["md5"]
        or any(committed(Path(k)) != v for k, v in SPEC["fixed_files"].items())
        or features.RATE != SPEC["audio"]["rate"]
    ):
        raise ValueError("Changed CaFE source or probe")
    waves, lengths = set(), []
    for wave in recordings("recorded"):
        waves.add(hashlib.sha256(wave.tobytes()).hexdigest())
        lengths.append(len(wave))
    if len(waves) != SOURCE["clips"]:
        raise ValueError("CaFE waveforms are not unique")
    write_json(
        INPUTS,
        {
            "plan": committed(PLAN),
            "file": digest(WAVS),
            "reader": committed(Path("scripts/v6_cafe.py")),
            "order": data.identity(design()),
            "distinct": len(waves),
            "seconds": sum(lengths) / features.RATE,
            "samples": data.identity(lengths),
            "folds": data.identity([(a.tolist(), b.tolist()) for a, b in cuts()]),
        },
    )


def arm_source(arm):
    if arm not in SPEC["arms"]:
        raise ValueError("Unsupported CaFE model")
    source = {"arm": arm, "inputs": committed(INPUTS)}
    if checkpoint := features.checkpoint(arm):
        expected = data.SPEC["models"][arm]
        if arm in ("continued", "wide"):
            release = PLAN.with_name("release_" + arm + "_dev.json")
            source["selection"] = committed(release)
            expected = json.loads(release.read_bytes())["weights"]
        if expected != digest(checkpoint):
            raise ValueError("Frozen checkpoint changed")
        source["model"] = expected
    return source


def path(arm, method):
    if arm not in SPEC["arms"] or method not in METHODS:
        raise ValueError("Unknown CaFE extraction")
    return ROOT / method / (arm + ".npz")


def verified(arm, method):
    file = path(arm, method)
    if not cached(file, arm_source(arm) | {"method": method}):
        raise ValueError(f"Missing or altered acoustic cache {file}")
    return file


def extract(arm):
    import torch

    source = arm_source(arm)
    lock = json.loads(INPUTS.read_bytes())
    if (
        lock["reader"] != committed(Path("scripts/v6_cafe.py"))
        or lock["plan"] != committed(PLAN)
        or any(digest(Path(p)) != h for p, h in SPEC["fixed_files"].items())
        or lock["file"] != digest(WAVS)
    ):
        raise ValueError("Training or audio manifest changed")
    model = None
    torch.set_num_threads(1)
    for method in METHODS:
        start = time.monotonic()
        target = path(arm, method)
        stamp = source | {"method": method}
        if cached(target, stamp):
            continue
        with torch.inference_mode():
            if model is None and features.checkpoint(arm):
                model = features.model_fn(arm)
            if arm == "duration_rms":
                bank = features.energy(list(recordings(method)))
            elif arm == "causal42":
                bank = features.acoustics(list(recordings(method)))
            elif arm == "emotion2vec_base":
                bank = features.teacher_states(model, list(recordings(method)))
            else:
                with np.load(verified("causal42", method)) as raw:
                    bank = features.local_states(model, raw["states"], raw["lengths"])
        save(target, stamp, bank)
        print(method, arm, bank["states"].shape, round(time.monotonic() - start, 1), flush=True)
        del bank


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["register", *SPEC["arms"]])
    args = parser.parse_args()
    if args.action == "register":
        register()
    else:
        extract(args.action)
