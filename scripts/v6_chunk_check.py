import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from adaptive_s2s.causal_frontend import CausalSpeechStem
from adaptive_s2s.chunk_acoustics import WaveContext
from adaptive_s2s.chunk_teacher import OfflineContext, convert, load_adaptation, merge
from scripts import run_v6_chunk as job
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed

AFTER = job.CHECK.with_name("chunk_adapted_parity.json")


def validate(offline, checks, limits):
    if (
        not 0 <= offline < limits["offline_error"]
        or not checks
        or any(
            not math.isfinite(e) or not 0 <= e < limits["fp32_chunk_error"] for e in checks.values()
        )
    ):
        raise ValueError(f"Acoustic parity failed {offline} {checks}")


def distance(a, b):
    if len(a) != len(b) or not a:
        raise ValueError("Inconsistent taps")
    errors = []
    for x, y in zip(a, b, strict=True):
        if x.shape != y.shape or not (x.isfinite().all() and y.isfinite().all()):
            raise ValueError("Invalid shape or value during acoustic replay")
        errors.append(float((x - y).abs().max()))
    return max(errors)


def rolling(stack, x):
    state = None
    values = []
    for chunk in x.split(4, dim=1):
        out, state = stack.step(chunk, state)
        values.append(out)
    return tuple(torch.cat(t, dim=1) for t in zip(*values, strict=True))


@torch.inference_mode()
def compare(context, x):
    if x.shape[0] != 1 or x.shape[1] % 4 or x.shape[1] <= context.shape.history * 4:
        raise ValueError("Test must cross the retention boundary")
    expected = context(x)
    merge(context)
    whole = context(x)
    split = x.shape[1] // 8 * 4
    prior = tuple(s[:, :split] for s in whole)
    prefix = context(x[:, :split])
    altered = context(torch.cat((x[:, :split], -x[:, split:]), dim=1))
    padded = context(torch.cat([x, x], dim=0), torch.tensor([x.shape[1], split]))
    full = tuple(s[:1] for s in padded)
    short = tuple(s[1:, :split] for s in padded)
    streaming = rolling(context, x)
    restarted = rolling(context, x[:, :split])
    return {
        "merge": distance(expected, whole),
        "roll": distance(whole, streaming),
        "prefix": distance(prior, prefix),
        "padding": max(distance(prior, short), distance(whole, full)),
        "reset": distance(tuple(h[:, :split] for h in streaming), restarted),
        "changed_future": distance(prior, tuple(h[:, :split] for h in altered)),
    }


def student(reference, path=None):
    context = convert(reference).eval()
    if path is not None:
        load_adaptation(context, torch.load(path, weights_only=True, map_location="cpu"))
    return context


@torch.inference_mode()
def wave_error(stem, network, x):
    model = WaveContext(stem, network)
    y = model(x)
    memory = None
    blocks = []
    for tick in x.split(1280, dim=1):
        z, memory = model.step(tick, memory)
        blocks.append(z)
    return distance((y,), (torch.cat(blocks, dim=1),))


def measure(adapted):
    from scripts.e2v_features import load_teacher

    cfg = job.design()
    source = committed(job.INPUTS)
    file = job.frozen() if adapted else None
    torch.manual_seed(cfg["adapt"]["seed"])
    reference = load_teacher("cpu")
    stem = CausalSpeechStem()
    stem.load_frontend(reference.state_dict())
    offline = OfflineContext.from_ssl(reference.state_dict())
    ticks = cfg["network"]["memory_chunks"] + 4
    x = torch.randn(1, 1280 * ticks) * 0.03
    with torch.no_grad():
        h, _ = stem.features(x)
        original = reference.extract_features(F.pad(x, (80, 0)) * 32)["x"]
        offline_error = distance((original,), (offline(h)[-1],))
    del reference
    context = student(offline, file)
    count = sum(p.numel() for p in context.parameters() if p.requires_grad)
    checks = compare(context, h)
    checks["waveform"] = wave_error(stem, context, x)
    validate(offline_error, checks, cfg["network"]["parity"])
    return {
        "inputs": source,
        "adapter": digest(file) if adapted else None,
        "check": committed(Path("scripts/v6_chunk_check.py")),
        "wave": committed(Path("src/adaptive_s2s/chunk_acoustics.py")),
        "stem": committed(Path("src/adaptive_s2s/causal_frontend.py")),
        "torch": str(torch.__version__),
        "ticks": ticks,
        "offline": offline_error,
        "parameters": count,
        "errors": checks,
        "passed": True,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--adapted", action="store_true")
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    result = measure(args.adapted)
    path = AFTER if args.adapted else job.CHECK
    if args.verify:
        committed(path)
        if result != json.loads(path.read_bytes()):
            raise ValueError("Different parity receipt")
    else:
        write_once(path, result)
    print(
        result["ticks"],
        result["offline"],
        max(result["errors"].values()),
        result["parameters"],
        digest(path),
    )
