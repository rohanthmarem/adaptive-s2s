from __future__ import annotations

import hashlib
import re
import time
from collections import Counter

from scripts.reasoning_direct_store import ROOT, digest, file_hash, read, require, sha
from scripts.reasoning_styletalk_pilot import PLAN, SEAL, checked, distribution, parts, pilot_keys
from scripts.reasoning_styletalk_release import git_blob

DESIGN = PLAN.with_name("cache_plan.json")
PILOT = PLAN.with_name("pilot.json")
WORK = ROOT / "out/reasoning/styletalk/train_cache"
SHARED = ("keys", "ticks", "tails", "timing", "pitch_level_clock", "contour", "causal42", "static32")


def verify(pin):
    require(file_hash(DESIGN) == pin, "cache_plan")
    config = read(DESIGN)
    for key, value in config["git_blobs"].items():
        require(git_blob((ROOT / key).read_bytes()) == value, "cache_source")
    prior = checked(config["pilot_plan"])
    require(file_hash(PILOT) == config["pilot_seal"], "pilot_seal")
    pilot = read(PILOT)
    require(pilot["guard"]["ok"] and pilot["matched"], "pilot_failed")
    for key in ("small", "wide"):
        arm = pilot["arms"][key]
        require(arm["passes"] and digest(arm) == pilot["guard"]["tasks"][key]["sha256"], "pilot_arm")
    require(config["models"] == prior["models"], "model_drift")
    return config


def layout(records):
    require(all(re.fullmatch("[a-f0-9]{64}", key) for key in records), "key")
    require(all((v["rate"], v["width"], v["channels"]) == (16000, 2, 1) for v in records.values()), "geometry")
    counts = Counter(v["sha256"] for v in records.values())
    repeated = [k for k, v in records.items() if counts[v["sha256"]] > 1]
    incomplete = [k for k, v in records.items() if counts[v["sha256"]] == 1 and v["frames"] < 1280]
    keys = [k for k, v in records.items() if counts[v["sha256"]] == 1 and v["frames"] >= 1280]
    return sorted(keys, key=lambda k: (records[k]["frames"] // 1280, k)), repeated, incomplete


def read_current(folder, key, meta):
    import numpy as np

    path = folder / (key + ".pcm")
    require(path.resolve() == path and path.is_file(), "signal_path")
    require(path.stat().st_size == meta["frames"] * 2 <= 8 * 2**20, "signal_size")
    data = path.read_bytes()
    require(sha(data) == meta["sha256"], "signal_digest")
    return np.frombuffer(data, "<i2").astype(np.float32) / 32768.0


def pool(inputs, lengths):
    import numpy as np

    require(sum(lengths) == len(inputs) and min(lengths) > 0, "pool_lengths")
    pieces = np.split(inputs.astype(np.float32), np.cumsum(lengths)[:-1])
    return np.stack([np.r_[x.mean(0), x.std(0)] for x in pieces])


def replay(firm, states, encode, wave, ticks, chunk, hidden, pooled):
    import numpy as np

    counter = np.r_[wave[:1280 * ticks], np.ones(1279, dtype=np.float32)]
    solo = firm.basis([counter])
    require(np.array_equal(chunk, solo["frames"]), "tail_leak")
    reference = states.local_states(encode, solo["frames"], solo["length"] * 4)["states"].astype(np.float32)
    require(hidden.shape == reference.shape, "solo_count")
    return (
        float(np.abs(reference - hidden).max()),
        float(np.abs(pool(reference, [ticks])[0] - pooled).max()),
    )


def persist(folder, name, arrays):
    import numpy as np

    path = folder / (name + ".npz")
    with path.open("xb") as output:
        np.savez(output, **arrays)
    with np.load(path, allow_pickle=False) as saved:
        require(set(saved.files) == set(arrays), "keys_changed")
        for label, array in arrays.items():
            require(np.array_equal(array, saved[label]), "roundtrip")
    if name == "wide":
        with np.load(folder / "small.npz", allow_pickle=False) as other:
            for field in SHARED:
                require(np.array_equal(other[field], arrays[field]), "changed_control")
    return {"sha256": file_hash(path), "bytes": path.stat().st_size}


def run_arm(name, config, folder):
    import numpy as np
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from scripts import v6_firm_features as firm
    from scripts import v6_language_features as states

    seal = read(SEAL)
    source = ROOT / seal["attempt"] / "current"
    require(source.resolve() == source and source.parent.parent.name == "train_audio", "folder")
    path = source / "manifest.json"
    require(file_hash(path) == seal["inventory"]["collection"], "manifest")
    records = read(path)
    keys, repeated, incomplete = layout(records)
    require(len(records) == 1838 and len(repeated) == 6, "cohort")
    ranked = sorted(pilot_keys(records), key=lambda key: records[key]["frames"] // 1280)
    require(digest(pilot_keys(records)) == read(PILOT)["arms"][name]["keys"], "pilot_keys")
    repeats = {ranked[j] for j in (0, 10, 21, 31)} | {keys[0], keys[-1]}
    spec = config["models"][name]
    arm = spec["release"]
    require(file_hash(states.checkpoint(arm)) == spec["sha256"], "checkpoint")
    load_start = time.perf_counter()
    encode = states.model_fn(arm)
    load_ms = (time.perf_counter() - load_start) * 1000
    chunks = {k: [] for k in (*SHARED[3:], "pooled")}
    front, model, solo, whole, errors = [], [], [], [], []
    frames_digest = hashlib.sha256()
    ticks, tails = map(np.asarray, zip(*(parts(records[key]["frames"]) for key in keys)))
    with torch.inference_mode():
        for first in range(0, len(keys), 4):
            group = keys[first:first+4]
            begin = time.perf_counter()
            waves = [read_current(source, key, records[key]) for key in group]
            start = time.perf_counter()
            raw = firm.basis(waves)
            ns, frames = raw["length"], raw["frames"]
            require(np.array_equal(ns, ticks[first:first+4]) and frames.shape == (ns.sum() * 4, 42), "ticks")
            frames_digest.update(np.ascontiguousarray(frames).tobytes())
            controls = firm.baselines(raw, waves)
            pieces = np.split(frames, ns.cumsum()[:-1] * 4)
            chunks["timing"].append(ns[:, None])
            chunks["static32"].append(np.stack([x[:, :32].mean(0) for x in pieces]))
            chunks["causal42"].append(pool(frames, ns * 4))
            for field in ("pitch_level_clock", "contour"):
                chunks[field].append(controls[field])
            mid = time.perf_counter()
            bank = states.local_states(encode, frames, ns * 4)
            hidden = bank["states"].astype(np.float32)
            require(np.array_equal(bank["lengths"], ns) and hidden.shape == (ns.sum(), spec["width"]), "hidden")
            pooled = pool(hidden, ns)
            chunks["pooled"].append(pooled)
            end = time.perf_counter()
            front.append((mid - start) * 1000)
            model.append((end - mid) * 1000)
            whole.append((end - begin) * 1000)
            for i, key in enumerate(group):
                if key in repeats:
                    then = time.perf_counter()
                    span = hidden[ns[:i].sum():ns[:i+1].sum()]
                    errors.append(replay(firm, states, encode, waves[i], ns[i], pieces[i], span, pooled[i]))
                    solo.append((time.perf_counter() - then) * 1000)
    require(len(errors) == len(repeats), "repeats")
    arrays = {"keys": np.asarray(keys, dtype="S64"), "ticks": ticks, "tails": tails}
    for key, blocks in chunks.items():
        array = np.concatenate(blocks, axis=0)
        require(len(array) == len(keys) and np.isfinite(array).all(), "finite")
        arrays[key] = array
    widths = {k: arrays[k].shape[1] for k in chunks}
    require(widths == config["widths"] | {"pooled": 2 * spec["width"]}, "layout")
    state_error, pool_error = map(max, zip(*errors))
    result = {
        "name": name, "ordered_keys": digest(keys), "repeated_rows": len(repeated), "short_rows": len(incomplete),
        "count": len(keys), "widths": widths, "ticks": int(ticks.sum()), "tail_samples": int(tails.sum()),
        "input_frames": frames_digest.hexdigest(), "load_ms": load_ms, "frontend_ms": distribution(front),
        "model_pool_ms": distribution(model), "cache_to_pool_ms": distribution(whole),
        "solo_repeat_ms": distribution(solo), "repeats": len(repeats),
        "max_state_error": state_error, "max_pool_error": pool_error,
        "passes": state_error <= spec["max_state"] and pool_error <= spec["max_pool"],
    }
    if name == "wide":
        small = read(folder / "small.json")
        fields = ("count", "ordered_keys", "input_frames", "ticks", "tail_samples", "repeats")
        require(all(result[k] == small[k] for k in fields), "changed_inputs")
        require(file_hash(folder / "small.npz") == small["cache"]["sha256"], "corrupt_small")
    if result["passes"]:
        result["cache"] = persist(folder, name, arrays)
    return result
