import argparse
import dataclasses
import math
import statistics
import time
from pathlib import Path

import torch

from adaptive_s2s.causal_frontend import CausalSpeechStem
from adaptive_s2s.chunk_acoustics import WaveContext
from adaptive_s2s.chunk_teacher import OfflineContext, merge
from scripts import run_v6_chunk as job
from scripts import v6_chunk_check as check
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed


def bytes_retained(state):
    buffers = {}

    def visit(value):
        if torch.is_tensor(value):
            storage = value.untyped_storage()
            buffers[(value.device, storage.data_ptr())] = storage.nbytes()
        elif dataclasses.is_dataclass(value):
            for f in dataclasses.fields(value):
                visit(getattr(value, f.name))
        elif isinstance(value, tuple):
            for member in value:
                visit(member)
        else:
            raise TypeError("Expected retained tensor state")

    visit(state)
    return sum(buffers.values())


def summary(values, deadline):
    if not values or any(not math.isfinite(t) or t < 0 for t in values):
        raise ValueError("Invalid elapsed times")
    order = sorted(values)
    n = len(order)
    return {
        "ticks": n,
        "median": statistics.median(order),
        "p95": order[math.ceil(0.95 * n) - 1],
        "p99": order[math.ceil(0.99 * n) - 1],
        "maximum": order[-1],
        "misses": sum(t > deadline for t in order),
    }


def build(adapted):
    from scripts.e2v_features import ROOT

    cfg = job.design()
    base = ROOT / cfg["base"]["filename"]
    if digest(base) != cfg["base"]["sha"]:
        raise ValueError("Unexpected teacher")
    committed(check.AFTER if adapted else job.CHECK)
    packet = job.frozen() if adapted else None
    weights = torch.load(base, map_location="cpu", weights_only=True, mmap=True)["model"]
    stem = CausalSpeechStem()
    stem.load_frontend(weights)
    context = check.student(OfflineContext.from_ssl(weights), packet)
    return WaveContext(stem, merge(context))


@torch.inference_mode()
def measure(model, x, *, warm, fill, now=time.perf_counter_ns):
    if x.ndim != 2 or x.shape[0] != 1 or x.shape[1] % 1280 or torch.get_num_threads() != 1:
        raise ValueError("Supply complete single-channel ticks on a single CPU thread")
    if x.device.type != "cpu" or x.dtype != torch.float32 or not x.isfinite().all():
        raise ValueError("Expected finite float32 CPU waveform")
    chunks = x.split(1280, dim=1)
    if not 0 < fill < len(chunks) or not 0 < warm < len(chunks):
        raise ValueError("Need room to exercise a full cache")
    state = None
    for piece in chunks[:warm]:
        _, state = model.step(piece, state)
    state = None
    delays = []
    outputs = []
    for piece in chunks:
        start = now()
        y, state = model.step(piece, state)
        end = now()
        delays.append((end - start) / 1e6)
        outputs.append(y)
    if not torch.cat(outputs, dim=1).isfinite().all():
        raise ValueError("Invalid acoustic state")
    return {
        "all": summary(delays, 80),
        "full": summary(delays[fill:], 80),
        "first_ms": delays[0],
        "state_bytes": bytes_retained(state),
        "parameters": sum(p.numel() for p in model.parameters()),
        "weight_bytes": sum(p.nbytes for p in model.parameters()),
        "fill": fill,
        "warm": warm,
        "timings_ms": delays,
    }


def run(adapted):
    cfg = job.design()
    name = "chunk_runtime" if adapted else "chunk_converted_runtime"
    path = job.PLAN.with_name(name + ".json")
    if path.exists():
        raise ValueError("This timing run has already been reported")
    model = build(adapted)
    generator = torch.Generator().manual_seed(cfg["adapt"]["seed"])
    x = torch.randn(1, 1280 * 512, generator=generator) * 0.03
    fill = cfg["network"]["memory_chunks"]
    result = measure(model, x, warm=fill + 4, fill=fill)
    info = {
        "plan": digest(job.PLAN),
        "parity": digest(check.AFTER if adapted else job.CHECK),
        "training": digest(job.FIT) if adapted else None,
        "runtime": committed(Path("scripts/v6_chunk_runtime.py")),
        "torch": str(torch.__version__),
        "platform": "M5 one CPU thread",
        "scope": "80ms generated PCM through speech stem and merged causal acoustic branch",
        "all": result["all"],
        "full": result["full"],
        "first_ms": result["first_ms"],
        "state_bytes": result["state_bytes"],
        "parameters": result["parameters"],
        "weight_bytes": result["weight_bytes"],
        "warm": result["warm"],
        "fill": result["fill"],
    }
    raw = job.ROOT / (name + ".json")
    write_once(raw, result)
    write_once(path, info | {"samples": digest(raw)})
    print(info["parameters"], info["state_bytes"], info["all"], digest(path), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--adapted", action="store_true")
    torch.set_num_threads(1)
    run(cli.parse_args().adapted)
