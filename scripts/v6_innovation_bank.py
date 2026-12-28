import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from scripts import run_v6_innovation as job
from scripts import v6_innovation_polish as panel
from scripts import v6_innovation_seal as seal
from scripts import v6_language_features as language
from scripts import v6_resolution_seal as previous
from scripts.v6_cache import cached, digest, save
from scripts.v6_rav_ratings_data import committed

SMALL = "guided_medium232"
RAW = "causal42"
TEACHER = "emotion2vec_base"
STORAGE = panel.HOME / "features"
SPEC = json.loads(job.PLAN.read_bytes())["evaluation"]
ARMS = (RAW, SMALL, "continued", "wide", "ordered", *job.ARMS, *SPEC["interventions"], TEACHER)
WIDTH = {
    RAW: 42,
    SMALL: 320,
    "continued": 384,
    "wide": 768,
    "ordered": 768,
    TEACHER: 768,
    "wide_change_only": 320,
    "continued_static": 640,
    "wide_static": 640,
    **{a: 640 for a in job.ARMS},
}


def moments(values, counts):
    if (
        values.ndim != 2
        or not all(values.shape)
        or counts.ndim != 1
        or not len(counts)
        or counts.dtype.kind not in "iu"
        or min(counts) < 1
        or int(counts.sum()) != len(values)
        or not np.isfinite(values).all()
    ):
        raise ValueError("Expected a complete, nonempty unpadded bank")
    result = np.empty((len(counts), values.shape[1] * 2), dtype=np.float64)
    begin = 0
    for row, n in zip(result, counts, strict=True):
        end = begin + int(n)
        h = values[begin:end].astype(np.float64)
        row[: h.shape[1]] = h.mean(0)
        row[h.shape[1] :] = h.std(0)
        begin = end
    return result


def subspace(pooled, part):
    if pooled.ndim != 2 or pooled.shape[1] % 4 or part not in ("first", "last"):
        raise ValueError("Two equal aligned blocks of means and deviations required")
    return pooled.reshape(len(pooled), 2, 2, -1)[:, :, int(part == "last")].reshape(len(pooled), -1)


def join(anchor, extra):
    if anchor.ndim != 2 or anchor.shape != extra.shape or anchor.shape[-1] % 2:
        raise ValueError("Two equal streams required")
    shape = (len(anchor), 2, -1)
    return np.concatenate((anchor.reshape(shape), extra.reshape(shape)), axis=2).reshape(
        len(anchor), -1
    )


def basis(width, target):
    if not width >= target > 0:
        raise ValueError("Need an injection into the source space")
    matrix = np.random.default_rng(32719).standard_normal((width, target))
    q, r = np.linalg.qr(matrix, mode="reduced")
    return q * np.sign(np.diag(r))


def project(states, n, target=320):
    matrix = basis(states.shape[1], target)
    result = np.empty((len(states), target), dtype="f2")
    for begin in range(0, len(states), 4096):
        subset = states[begin : begin + 4096].astype(np.float64)
        result[begin : begin + len(subset)] = subset @ matrix
    return moments(result, n)


def causal(model, x, lengths, batch=16):
    if (
        model.training
        or x.ndim != 2
        or lengths.ndim != 1
        or not len(lengths)
        or lengths.dtype.kind not in "iu"
        or min(lengths) < 4
        or np.any(lengths % 4)
        or lengths.sum() != len(x)
        or batch < 1
        or not np.isfinite(x).all()
    ):
        raise ValueError("Misaligned features or unfrozen model")
    split = torch.from_numpy(x).split(lengths.tolist())
    order = np.argsort(lengths, kind="stable")
    bank = None
    maximum = 0.0
    for start in range(0, len(order), batch):
        group = order[start : start + batch]
        frames = pad_sequence([split[i] for i in group], batch_first=True).float()
        latent = model.encode(frames)[0]
        if latent.ndim != 3 or latent.shape[:2] != (len(group), frames.shape[1] // 4):
            raise ValueError("Changed time grid")
        state = None
        pieces = []
        at = 0
        for size in itertools.cycle((1, 2, 3, 5, 11)):
            chunk = frames[:, at : at + size * 4]
            y, state = model.encode(chunk, state)
            pieces.append(y)
            at += chunk.size(1)
            if at == frames.size(1):
                break
        reproduced = torch.cat(pieces, 1)
        if reproduced.shape != latent.shape or not torch.isfinite(reproduced).all():
            raise ValueError("Invalid streamed state")
        maximum = max(maximum, (latent - reproduced).abs().max().item())
        if maximum > 0.00015:
            raise ValueError(f"Streaming hidden states diverged {maximum}")
        if bank is None:
            bank = language.Bank(lengths // 4, latent.shape[2])
        bank.add(group, latent.float().numpy())
    data = bank.finish()
    return data["states"], data["lengths"], maximum


def path(arm):
    if arm not in ARMS:
        raise ValueError("Unregistered feature source")
    return STORAGE / (arm + ".npz")


def parents(arm):
    if arm == RAW:
        return ()
    if arm == "wide_change_only":
        return ("wide_delta",)
    if arm.endswith("_static"):
        return (SMALL, arm.removesuffix("_static"))
    if arm in job.ARMS:
        return (RAW, SMALL)
    return (RAW,)


def signature(arm):
    path(arm)
    info = {
        "arm": arm,
        "code": digest(Path(__file__)),
        "audio": digest(panel.PANEL),
        "spec": digest(panel.RULES),
        "register": digest(job.PLAN),
        "trained": digest(job.LOCK),
        "frontend": digest(Path("src/adaptive_s2s/causal_prosody.py")),
        "extractor": digest(Path(language.__file__)),
        "parents": {name: digest(verified(name)) for name in parents(arm)},
    }
    if arm == "ordered":
        info["previous"] = digest(previous.job.LOCK)
        info["resolution"] = digest(Path("src/adaptive_s2s/resolution.py"))
        info["previous_loader"] = digest(Path(previous.__file__))
    if arm == TEACHER:
        info["teacher"] = digest(language.TEACHER)
        if info["teacher"] != language.data.SPEC["models"][TEACHER]:
            raise ValueError("Unexpected teacher checkpoint")
        info["config"] = digest(language.TEACHER.with_name("config.yaml"))
        info["teacher_loader"] = digest(Path("scripts/e2v_features.py"))
    return info


def verified(arm):
    output = path(arm)
    if output.is_symlink() or not cached(output, signature(arm)):
        raise ValueError(f"Missing or stale features for {arm}")
    return output


def read(arm):
    with np.load(verified(arm), allow_pickle=False) as data:
        values = data["pooled"]
    if (
        values.shape != (SPEC["n"], 2 * WIDTH[arm])
        or values.dtype != np.float64
        or not np.isfinite(values).all()
    ):
        raise ValueError("Incomplete speaker probe features")
    return values


def teacher(waves, model):
    order = np.argsort([len(w) for w in waves], kind="stable")
    result = np.empty((len(waves), 1536), dtype=np.float64)
    frames = 0
    for start in range(0, len(order), 128):
        idx = order[start : start + 128]
        hidden = language.teacher_states(model, [waves[i] for i in idx])
        result[idx] = moments(hidden["states"], hidden["lengths"])
        frames += len(hidden["states"])
        print("teacher_progress", start + len(idx), frames, flush=True)
    return {"pooled": result, "frames": np.array(frames)}


def network(arm):
    if arm in job.ARMS:
        return seal.load_encoder(arm)
    if arm == SMALL:
        return seal.anchor_model(job.design())
    if arm in ("continued", "wide"):
        source = committed(job.INPUTS)["parents"][arm]
        return job.worker.read_parent(job.ROOT / (arm + ".pt"), source)
    if arm == "ordered":
        return previous.load_encoder(arm)
    raise ValueError("Unrecognized network")


def calculate(arm):
    if arm == RAW:
        raw = language.acoustics(panel.read())
        return {**raw, "pooled": moments(raw["states"], raw["lengths"])}
    if arm == TEACHER:
        return teacher(panel.read(), language.model_fn(TEACHER))
    if arm == "wide_change_only":
        return {"pooled": subspace(read("wide_delta"), "last")}
    if arm.endswith("_static"):
        with np.load(verified(arm.removesuffix("_static")), allow_pickle=False) as f:
            return {"pooled": join(read(SMALL), f["projected"])}
    with np.load(verified(RAW), allow_pickle=False) as d:
        x, n = d["states"], d["lengths"]
    states, lengths, parity = causal(network(arm), x, n)
    pooled = moments(states, lengths)
    data = {"pooled": pooled, "parity": np.array(parity), "ticks": np.array(len(states))}
    if arm in ("continued", "wide"):
        data["projected"] = project(states, lengths)
    if arm in job.ARMS and not np.array_equal(subspace(pooled, "first"), read(SMALL)):
        raise ValueError("The independent anchor changed")
    return data


def run(arm):
    start = time.monotonic()
    panel.checked()
    seal.sealed()
    committed(panel.RULES)
    output = path(arm)
    meta = signature(arm)
    if not cached(output, meta):
        if output.exists():
            raise ValueError("Refusing to replace a different feature pass")
        with torch.inference_mode():
            item = calculate(arm)
        if item["pooled"].shape != (SPEC["n"], WIDTH[arm] * 2):
            raise ValueError("Missing hidden states")
        save(output, meta, item)
    read(arm)
    with np.load(output, allow_pickle=False) as z:
        print(
            arm,
            z["pooled"].shape,
            {k: z[k].item() for k in ("ticks", "frames", "parity") if k in z},
            round(time.monotonic() - start, 3),
            flush=True,
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=ARMS)
    run(parser.parse_args().arm)
