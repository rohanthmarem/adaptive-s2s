from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from adaptive_s2s import deep_voice as deep
from adaptive_s2s import gated_wave as wave
from adaptive_s2s import long_speech as data
from adaptive_s2s.listener_reference import pool
from scripts.v6_chunk_gpu import digest

PROGRAM = "v6_long_speech_gpu.py"
TAPS = {"adapted": (4, 8, 16, 24), "raw": (4, 8, 16)}
KEYS = {"adapted": ("wf4", "wf8", "wf16", "pair24"), "raw": ("raw4", "raw8", "raw16")}
NAMES = KEYS["adapted"] + KEYS["raw"]
SHAPE = wave.Geometry(taps=TAPS["adapted"])
ASSETS = {
    PROGRAM,
    "scripts/v6_chunk_gpu.py",
    "base.json",
    "plan.json",
    "prefix.pt",
    "pair.pt",
    "LICENSE",
} | {
    f"adaptive_s2s/{name}.py"
    for name in ("gated_wave", "chunk_teacher", "deep_voice", "listener_reference", "long_speech")
}
PACKS = [f"stems_{n:03d}.npz" for n in range(data.SIZE // data.GROUP)]
WITNESSES = [0, 139, 279]
TICKS = 32


def models(state, prefix, update, device):
    raw_shape = replace(SHAPE, taps=TAPS["raw"])
    raw_teacher = wave.GatedContext.from_ssl(state, raw_shape)
    with torch.device("meta"):
        raw = wave.GatedContext(raw_shape, causal=True)
    weights = raw_teacher.state_dict()
    weights["position.weight"] = weights["position.weight"][:, :, : raw_shape.kernel // 2 + 1]
    raw.load_state_dict(weights, assign=True)
    raw.requires_grad_(False).eval()
    teacher = wave.GatedContext.from_ssl(state, SHAPE)
    core = deep.extend(teacher, prefix, 16)
    wave.load_adaptation(core, update)
    return {"adapted": wave.merge(core).to(device), "raw": raw.to(device)}


def validate(arrays, witness):
    for table, n in ((arrays, data.SIZE), (witness, len(WITNESSES))):
        if set(table) != set(NAMES) or len(table) != len(NAMES):
            raise ValueError("Unexpected branches")
        for key in NAMES:
            v = table[key]
            if (
                v.dtype != np.float32
                or v.shape != (n, 2048)
                or not np.isfinite(v).all()
                or (v[:, 1024:] < 0).any()
            ):
                raise ValueError("Invalid pooled hidden statistics")
            if key == "pair24" and np.any(np.linalg.norm(v, axis=1) > 1.00001):
                raise ValueError("Expected directional statistics on layer 24")


def compare(current, expected, limit):
    if (
        set(current) != set(NAMES)
        or set(expected) != set(NAMES)
        or not np.isfinite(limit)
        or limit < 0
    ):
        raise ValueError("Unknown witness")
    error = 0.0
    for key, a in current.items():
        b = expected[key]
        if a.shape != b.shape or not a.size or a.dtype != np.float32 or b.dtype != np.float32:
            raise ValueError("Different witness shapes or precision")
        diff = float(np.max(np.abs(a - b)))
        if not np.isfinite(diff) or diff > limit:
            raise ValueError(f"{key} differs by {diff}")
        error = max(error, diff)
    return error


@torch.inference_mode()
def encode(nets, sample, device):
    if (
        set(nets) != set(TAPS)
        or sample.ndim != 2
        or sample.dtype != np.float16
        or not 0 < len(sample) <= 4 * data.MAX_TICKS
        or len(sample) % 4
        or not np.isfinite(sample).all()
    ):
        raise ValueError("Invalid complete audio frames or models")
    outputs = {}
    x = torch.from_numpy(sample).to(device=device, dtype=torch.float32)[None]
    n = np.array([len(sample)], np.int64)
    for name, taps in TAPS.items():
        net = nets[name]
        if (
            net.training
            or any(p.requires_grad for p in net.parameters())
            or not net.causal
            or net.shape.taps != taps
            or net.shape.stem != sample.shape[1]
        ):
            raise ValueError("Incorrect model type, training mode or exposure")
        for key, y in zip(KEYS[name], net(x), strict=True):
            if y.dtype != torch.float32 or y.shape != (1, len(sample), net.shape.width):
                raise ValueError("Changed layer shape or precision")
            frames = F.normalize(y, p=2.0, dim=-1, eps=1e-12) if key == "pair24" else y
            outputs[key] = pool(frames[0].cpu().numpy(), n)[0]
    return outputs


def configuration(root, job):
    req = json.loads((root / "request.json").read_bytes())
    files = req["files"]
    samples = req["samples"]
    if (
        not re.fullmatch("[a-f0-9]{32}", job)
        or req["job"] != job
        or not re.fullmatch("[0-9a-f]{64}", req["order"])
        or set(files) != ASSETS | set(PACKS)
        or req["n"] != data.SIZE
        or len(samples) != data.SIZE
        or any(type(n) is not int or not 0 < n <= data.SAMPLES * data.MAX_TICKS for n in samples)
        or req["ticks"] != sum((n + data.SAMPLES - 1) // data.SAMPLES for n in samples)
        or any(
            not re.fullmatch("[0-9a-f]{64}", v) or digest(root / k) != v for k, v in files.items()
        )
        or digest(Path(__file__)) != files[PROGRAM]
    ):
        raise ValueError("Inconsistent long-form transfer")
    plan = json.loads((root / "plan.json").read_bytes())
    execution = plan["execution"]
    if (
        plan["study"] != "long_utterance_transfer"
        or execution["cpu_replay_ticks"] != TICKS
        or execution["cpu_replay_witness"] != WITNESSES
        or execution["full_repeat"] != WITNESSES
        or execution["full_repeat_atol"] != 0
        or tuple(execution["remote_outputs"]) != NAMES
        or plan["inference"]["train"] != "none"
        or execution["block_size"] != data.GROUP
    ):
        raise ValueError("Unexpected test contract")
    return req


def network(root, device):
    from huggingface_hub import hf_hub_download

    cfg = json.loads((root / "base.json").read_bytes())["base"]
    path = Path(
        hf_hub_download(
            repo_id=cfg["repo"], filename=cfg["filename"], revision=cfg["revision"], token=False
        )
    )
    if path.stat().st_size != cfg["bytes"] or digest(path) != cfg["sha"]:
        raise ValueError("Mismatched WavLM source")
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    prefix, update = [
        torch.load(root / name, map_location="cpu", weights_only=True)
        for name in ("prefix.pt", "pair.pt")
    ]
    return models(state, prefix, update, device)


def unpack(path, lengths):
    with np.load(path, allow_pickle=False) as f:
        if len(f.files) != 2:
            raise ValueError("Changed acoustic pack")
        return data.validate(f, lengths)


def stacked(rows):
    return {key: np.stack([r[key] for r in rows]) for key in NAMES}


def run(root, job):
    began = time.monotonic()
    out = root / "results"
    out.mkdir(exist_ok=True)
    device = torch.cuda.get_device_name()
    if "T4" not in device.split() or any(out.iterdir()):
        raise ValueError("Require a fresh T4 job")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    request = configuration(root, job)
    print("verified", device, request["n"], request["ticks"], flush=True)
    nets = network(root, "cuda")
    rows = []
    witnesses = []
    repeats = []
    loaded = time.monotonic()
    for name in PACKS:
        start = len(rows)
        parts = unpack(root / name, request["samples"][start : start + data.GROUP])
        for frames in parts:
            output = encode(nets, frames, "cuda")
            if len(rows) in WITNESSES:
                repeats.append(compare(output, encode(nets, frames, "cuda"), 0))
                witnesses.append(encode(nets, frames[: TICKS * 4], "cuda"))
            rows.append(output)
        print(
            "completed",
            len(rows),
            round(time.monotonic() - loaded, 2),
            torch.cuda.max_memory_allocated(),
            flush=True,
        )
    arrays = stacked(rows)
    check = stacked(witnesses)
    validate(arrays, check)
    hashes = {}
    for name, values in (("hidden.npz", arrays), ("witness.npz", check)):
        dest = out / name
        with dest.open("xb") as stream:
            np.savez(stream, **values)
        hashes[name] = digest(dest)
    receipt = {
        "job": job,
        "request": digest(root / "request.json"),
        "device": device,
        "n": len(rows),
        "ticks": request["ticks"],
        "witness": WITNESSES,
        "full_repeat": repeats,
        "outputs": hashes,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "seconds": time.monotonic() - began,
        "setup": loaded - began,
        "peak": torch.cuda.max_memory_allocated(),
    }
    with (out / "receipt.json").open("x") as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
    print("sealed", job, len(rows), round(receipt["seconds"], 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    run(Path.cwd(), parser.parse_args().job)
