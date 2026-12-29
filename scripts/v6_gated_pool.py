from __future__ import annotations

import argparse
import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from adaptive_s2s import gated_wave as wave
from scripts import run_v6_gated as job
from scripts import v6_context_pool as existing
from scripts import v6_gated_features as source
from scripts import v6_gated_replay as replay
from scripts.v6_cache import digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed

audio = existing.bank
ROOT = job.ROOT / "pool"
SPEC = job.PLAN.with_name("wf_readout_plan.json")
PLAN = json.loads(SPEC.read_bytes())
INPUTS = SPEC.with_name("wf_readout_inputs.json")
FIT = SPEC.with_name("wf_readout_fit.json")
PRED = SPEC.with_name("wf_readout_predictions.json")
OUT = SPEC.with_name("wf_readout_test.json")
DEV = audio.DEV
LIMITS = PLAN["generated_speaker_features"]["limits"]
TAPS = {"raw": (4, 8, 16), "wf": (4, 8, 12, 16)}
ORIGINAL = ("small", "wide_delta", "early", "middle")
WIDTHS = {key: existing.PLAN["widths"][key] for key in ORIGINAL} | {
    name + str(k): 2048 for name, taps in TAPS.items() for k in taps
}


def protocol():
    job.design()
    existing.protocol()
    if (
        committed(SPEC) != PLAN
        or sha(job.PLAN) != PLAN["base"]
        or sha(job.CHECK) != PLAN["parity"]
        or existing.PLAN["training"] != PLAN["selection"]
        or audio.STEM_TICKS != LIMITS["ticks"]
        or PLAN["views"]["gated"] != ["small", "wide_delta", "wf4", "wf8", "wf16"]
        or set(WIDTHS) != set().union(*PLAN["views"].values())
        or any(len(view) != 5 for view in PLAN["views"].values())
    ):
        raise ValueError("Incompatible listening trial")
    return PLAN


def require(split, build):
    if split not in (DEV, *audio.DOMAINS):
        raise ValueError("Unknown feature partition")
    if split != DEV and (not FIT.is_file() or set(committed(FIT)["models"]) != set(PLAN["views"])):
        raise ValueError("Complete training first")
    if build and ((INPUTS.exists() or FIT.exists()) if split == DEV else PRED.exists()):
        raise ValueError("Speech views already sealed")


def batches(ticks):
    counts = audio.valid_ticks(ticks)
    cap = LIMITS["frames_per_batch"]
    if counts.max() * 4 > cap:
        raise ValueError("Oversized single turn")
    order = counts.argsort(kind="stable")
    first = 0
    while first < len(counts):
        end = first + 1
        while (
            end < len(counts)
            and end - first < LIMITS["batch"]
            and counts[order[end]] * 4 * (end + 1 - first) <= cap
        ):
            end += 1
        yield order[first:end]
        first = end


def validate(values, branch, rows):
    if (
        branch not in TAPS
        or set(values) != {branch + str(k) for k in TAPS[branch]}
        or rows <= 0
        or any(
            x.shape != (rows, 2048) or x.dtype != np.float32 or not np.isfinite(x).all()
            for x in values.values()
        )
    ):
        raise ValueError("Missing or invalid WavLM view")


@torch.inference_mode()
def encode(model, frames, ticks, branch):
    if branch not in TAPS:
        raise ValueError("Unknown context")
    parts = audio.sequences(frames, ticks)
    values = {branch + str(k): np.empty((len(parts), 2048), np.float32) for k in TAPS[branch]}
    for group in batches(ticks):
        x = pad_sequence([torch.from_numpy(parts[i]).float() for i in group], batch_first=True)
        lengths = audio.valid_ticks(ticks[group]) * 4
        n = torch.from_numpy(lengths)
        mask = torch.arange(x.size(1))[None] < n[:, None]
        for k, state in zip((4, 8, 12, 16), model(x, n), strict=True):
            if k in TAPS[branch]:
                if state.shape != (*x.shape[:2], 1024) or state.dtype != torch.float32:
                    raise ValueError("Unexpected hidden states")
                values[branch + str(k)][group] = audio.src.features.pool(
                    state[mask].numpy(), lengths
                )
    validate(values, branch, len(parts))
    return values


@contextmanager
def recordings(split):
    if split == DEV:
        rows, _, _ = source.selection()
        dev = source.indices(rows, DEV)
        read = source.pcm_reader(rows)
        old = audio.src.development()
        names = [rows[i]["id"] for i in dev]
        counts = np.array([rows[i]["n_ticks"] for i in dev], dtype=np.int64)

        def originals(first, end):
            return [read(i) for i in dev[first:end]]

        if names != committed_order() or not np.array_equal(old["ticks"][: len(dev)], counts):
            raise ValueError("Development ordering mismatch")
        with audio.italy.archive() as z:
            other = audio.italian_data(z, old, len(dev))
            yield [(names, counts, originals), other]
    else:
        with audio.panel(split) as groups:
            if any(ready for ready, _ in groups):
                raise ValueError("A new frontend requires PCM")
            yield [item for ready, item in groups]


def committed_order():
    path = Path(audio.job.design()["data"]["manifest"])
    if digest(path) != committed(audio.job.INPUTS)["manifest"]:
        raise ValueError("Development feature order changed")
    return json.loads(path.read_bytes())["ids"]


def raw_context(teacher):
    if teacher.causal or any(p.requires_grad for p in teacher.parameters()):
        raise ValueError("Expected frozen unrestricted teacher")
    shape = teacher.shape
    with torch.device("meta"):
        model = wave.GatedContext(shape, causal=True)
    weights = teacher.state_dict()
    weights["position.weight"] = weights["position.weight"][:, :, : shape.kernel // 2 + 1]
    model.load_state_dict(weights, assign=True)
    return model.requires_grad_(False).eval()


def model_for(branch):
    if branch not in TAPS:
        raise ValueError("Unknown gated model")
    state = source.proof.pretrained()
    frontend = source.proof.stem(state)
    teacher = wave.GatedContext.from_ssl(state)
    if branch == "raw":
        return frontend, raw_context(teacher)
    model = wave.convert(teacher)
    path = job.frozen()
    if digest(path) != committed(replay.CHECK)["weights"]:
        raise ValueError("Altered trained weights")
    wave.load_adaptation(model, torch.load(path, map_location="cpu", weights_only=True))
    return frontend, wave.merge(model)


def stamp(split, branch):
    if branch not in TAPS:
        raise ValueError("Unknown branch")
    paths = [
        SPEC,
        job.INPUTS,
        job.CHECK,
        Path("scripts/v6_gated_pool.py"),
        Path("scripts/v6_gated_features.py"),
        Path("scripts/v6_italian_data.py"),
        Path("src/adaptive_s2s/listener_reference.py"),
        Path("scripts/v6_context_pool.py"),
    ]
    if branch == "wf":
        check = committed(replay.CHECK)
        if (
            check["fit"] != sha(job.FIT)
            or check["replay"] != sha(Path("scripts/v6_gated_replay.py"))
            or any(check["max_errors"]["future"] + check["max_errors"]["reset"])
        ):
            raise ValueError("Unverified adapted streaming")
        paths.extend([replay.CHECK, job.FIT])
    if committed(job.INPUTS)["pins"] != {p.as_posix(): sha(p) for p in source.SOURCES}:
        raise ValueError("Mismatched frontend version")
    return {
        "split": split,
        "branch": branch,
        "pins": {str(p): sha(p) for p in paths},
        "reference": existing.pinned(split),
    }


def collect(split, branch, build=False, seconds=None):
    started = time.monotonic()
    require(split, build)
    protocol()
    meta = stamp(split, branch)
    files = {}
    outputs = {branch + str(k): [] for k in TAPS[branch]}
    models = None
    offset = 0
    with recordings(split) as groups:
        for group, (names, ticks, load) in enumerate(groups):
            if len(names) != len(ticks) or len(set(names)) != len(names):
                raise ValueError("Duplicate or missing recordings")
            for i in range(0, len(names), LIMITS["samples"]):
                j = min(len(names), i + LIMITS["samples"])
                counts = audio.valid_ticks(ticks[i:j])
                marker = meta | {
                    "rows": audio.italy.key(names[i:j]),
                    "ticks": counts.tolist(),
                    "group": group,
                    "offset": offset,
                }
                path = ROOT / split / branch / f"{offset:05d}.npz"
                values = audio.block(path, marker, build)
                if values is None:
                    if seconds is not None and time.monotonic() - started >= seconds:
                        print("Paused", split, branch, offset, flush=True)
                        return None
                    if models is None:
                        models = model_for(branch)
                    frontend, context = models
                    frames = audio.convolve(load(i, j), counts, frontend, "cpu", LIMITS["batch"])
                    computed = encode(context, frames, counts, branch)
                    save(path, marker, computed)
                    values = audio.block(path, marker, False)
                    if any(not np.array_equal(v, values[k]) for k, v in computed.items()):
                        raise ValueError("Changed pooled features")
                    print(
                        split,
                        branch,
                        offset + j - i,
                        round(time.monotonic() - started, 2),
                        flush=True,
                    )
                validate(values, branch, j - i)
                for k, v in values.items():
                    outputs[k].append(v)
                files[path.name] = digest(path)
                offset += j - i
    if stamp(split, branch) != meta:
        raise ValueError("Listening inputs changed")
    data = {k: np.concatenate(xs) for k, xs in outputs.items()}
    validate(data, branch, offset)
    return data, {"inputs": meta, "rows": offset, "parts": files}


def combine(split):
    require(split, False)
    config = protocol()
    old, base = existing.sources(split)
    if split == DEV and committed(existing.INPUTS) != base:
        raise ValueError("Prior speaker features altered")
    views = {key: old[key] for key in ORIGINAL}
    del old
    n = len(views["small"])
    records = {}
    for name in TAPS:
        result, record = collect(split, name)
        views.update(result)
        records[name] = record
    if set(views) != set(WIDTHS) or any(
        x.shape != (n, WIDTHS[k]) or x.dtype != np.float32 or not np.isfinite(x).all()
        for k, x in views.items()
    ):
        raise ValueError("Incompatible gated features")
    return views, {
        "protocol": sha(SPEC),
        "primary": config["primary"],
        "original": base,
        "parts": records,
        "hashes": {k: audio.src.array_hash(v) for k, v in views.items()},
        "rows": n,
    }


def development():
    data, record = combine(DEV)
    if committed(INPUTS) != record:
        raise ValueError("Development inputs changed")
    return data


def main(args):
    if args.split == "verify":
        print("Verified", len(development()["small"]), digest(INPUTS))
    elif args.split == "seal":
        require(DEV, True)
        _, record = combine(DEV)
        write_once(INPUTS, record)
        print("Sealed", record["rows"], digest(INPUTS))
    else:
        if args.branch is None or args.seconds <= 0:
            raise ValueError("Specify the frozen branch and positive budget")
        result = collect(args.split, args.branch, True, args.seconds)
        if result is not None:
            print("Complete", args.split, args.branch, result[1]["rows"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=[DEV, *audio.DOMAINS, "seal", "verify"])
    parser.add_argument("--branch", choices=list(TAPS))
    parser.add_argument("--seconds", type=int, default=900)
    torch.set_num_threads(1)
    main(parser.parse_args())
