from __future__ import annotations

import math
import re
import time
from collections import Counter
from pathlib import Path

from scripts.reasoning_direct_store import ROOT, digest, file_hash, read, require, sha
from scripts.reasoning_styletalk_release import git_blob

PLAN = ROOT / "experiments/reasoning/styletalk/pilot_plan.json"
SEAL = PLAN.with_name("train_audio.json")
WORK = ROOT / "out/reasoning/styletalk/encoder_pilot"


def checked(pin):
    require(file_hash(PLAN) == pin, "plan")
    config = read(PLAN)
    require(file_hash(SEAL) == config["train_seal"], "training_seal")
    for name, expected in config["git_blobs"].items():
        require(git_blob((ROOT / name).read_bytes()) == expected, "source")
    return config


def pilot_keys(records):
    counts = Counter(v["sha256"] for v in records.values())
    keys = [k for k, v in records.items() if counts[v["sha256"]] == 1 and v["frames"] >= 1280]
    require(len(keys) >= 32, "not_enough")
    return sorted(keys, key=lambda k: sha(("styletalk_pilot_v1:" + k).encode()))[:32]


def parts(frames):
    require(frames >= 1280, "short")
    return divmod(frames, 1280)


def load_waves():
    import numpy as np

    source = read(SEAL)
    directory = ROOT / source["attempt"] / "current"
    require(directory.resolve() == directory and directory.parent.parent.name == "train_audio", "folder")
    manifest = directory / "manifest.json"
    require(file_hash(manifest) == source["inventory"]["collection"], "manifest")
    records = read(manifest)
    require(len(records) == 1838, "count")
    keys = pilot_keys(records)
    waves = []
    for key in keys:
        require(re.fullmatch("[0-9a-f]{64}", key), "key")
        row = records[key]
        path = directory / (key + ".pcm")
        require(path.resolve() == path and path.is_file(), "path")
        require((row["rate"], row["width"], row["channels"]) == (16000, 2, 1), "geometry")
        require(path.stat().st_size == 2 * row["frames"] <= 8 * 2**20, "size")
        raw = path.read_bytes()
        require(sha(raw) == row["sha256"], "signal")
        waves.append(np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0)
    return waves, digest(keys)


def distribution(values):
    values = sorted(values)
    return {"median": values[(len(values) - 1) // 2], "p95": values[math.ceil(len(values) * .95) - 1],
            "count": len(values), "total": sum(values)}


def run_arm(name, config):
    import numpy as np
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from scripts import v6_firm_features as firm
    from scripts import v6_language_features as states

    arm = config["models"][name]
    release = arm["release"]
    require(file_hash(states.checkpoint(release)) == arm["sha256"], "model_pin")
    waves, identity = load_waves()
    started = time.perf_counter()
    encode = states.model_fn(release)
    load_ms = (time.perf_counter() - started) * 1000
    ticks = np.array([parts(len(x))[0] for x in waves])
    tails = [parts(len(x))[1] for x in waves]
    order = np.argsort(ticks, kind="stable")
    repeat = set(order[[0, 10, 21, 31]].tolist())
    frontend, inference, singles, errors, pooled = [], [], [], [], []
    with torch.inference_mode():
        for ids in order.reshape(-1, 4):
            batch = [waves[i] for i in ids]
            start = time.perf_counter()
            raw = firm.basis(batch)
            ns = raw["length"]
            require(np.array_equal(ns, ticks[ids]) and raw["frames"].shape == (4 * ns.sum(), 42), "ticks")
            controls = firm.baselines(raw, batch)
            require(controls["contour"].shape == (4, 16) and np.isfinite(controls["contour"]).all(), "controls")
            mid = time.perf_counter()
            bank = states.local_states(encode, raw["frames"], ns * 4)
            h = bank["states"].astype(np.float32)
            require(np.array_equal(bank["lengths"], ns) and h.shape == (ns.sum(), arm["width"]), "hidden")
            groups = np.split(h, ns.cumsum()[:-1])
            summaries = np.stack([np.r_[x.mean(0), x.std(0)] for x in groups])
            require(np.isfinite(summaries).all(), "pooling")
            end = time.perf_counter()
            frontend.append((mid - start) * 1000)
            inference.append((end - mid) * 1000)
            for position, index in enumerate(ids):
                if index not in repeat:
                    continue
                n = ticks[index]
                wave = waves[index]
                counter = np.r_[wave[:1280 * n], np.ones(1279, dtype=np.float32)]
                began = time.perf_counter()
                solo = firm.basis([counter])
                exact = raw["frames"][4 * ns[:position].sum():4 * ns[:position+1].sum()]
                require(np.array_equal(solo["frames"], exact), "tail_leak")
                vals = states.local_states(encode, solo["frames"], solo["length"] * 4)["states"].astype(np.float32)
                selected = np.r_[vals.mean(0), vals.std(0)]
                singles.append((time.perf_counter() - began) * 1000)
                errors.append(float(np.abs(groups[position] - vals).max()))
                pooled.append(float(np.abs(summaries[position] - selected).max()))
    require(len(errors) == 4, "repeats")
    return {
        "arm": name, "keys": identity, "clips": len(waves), "load_ms": load_ms,
        "ticks": int(ticks.sum()), "discarded_samples": int(sum(tails)), "largest_tail": max(tails),
        "front_ms_batch4": distribution(frontend), "model_pool_ms_batch4": distribution(inference),
        "solo_front_model_pool_ms": distribution(singles), "state_errors": errors, "pooled_errors": pooled,
        "torch": torch.__version__, "numpy": np.__version__,
        "passes": max(errors) <= arm["max_state"] and max(pooled) <= arm["max_pool"],
    }
