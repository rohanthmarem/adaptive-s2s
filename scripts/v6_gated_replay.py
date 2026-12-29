import argparse
from pathlib import Path

import torch

from adaptive_s2s import gated_wave as wave
from scripts import run_v6_gated as job
from scripts import v6_gated_compat as proof
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed

CHECK = job.PLAN.with_name("wf_adapted_check.json")


@torch.inference_mode()
def replay(model, x):
    if x.ndim != 3 or x.shape[1] < 8 or x.shape[1] % 4:
        raise ValueError("Replay needs multiple complete ticks")
    steps = []
    cache = None
    for tick in x.split(4, 1):
        row, cache = model.step(tick, cache)
        steps.append(row)
    return [torch.cat(rows, dim=1) for rows in zip(*steps, strict=True)]


@torch.inference_mode()
def compare(teacher, values, x, limit):
    model = wave.convert(teacher)
    wave.load_adaptation(model, values)
    if any(not torch.count_nonzero(p) for name, p in values.items() if name.endswith("up.weight")):
        raise ValueError("At least one projection received no update")
    model.eval()
    expected = model(x)
    merged = wave.merge(model)
    actual = merged(x)
    report = {"merged": proof.gaps(expected, actual, limit)}
    stream = replay(merged, x)
    report["stream"] = proof.gaps(actual, stream, limit)
    report["reset"] = proof.gaps(stream, replay(merged, x), 0)
    n = x.shape[1]
    cut = (n // 8) * 4
    short = [t[:, :cut] for t in actual]
    changed = x.clone()
    changed[:, cut:] = 0

    def first(xs):
        return [t[:, :cut] for t in xs]

    report["future"] = proof.gaps(short, first(merged(changed)), 0)
    report["prefix"] = proof.gaps(short, merged(x[:, :cut]), limit)
    lengths = torch.full((len(x),), cut, dtype=torch.int64, device=x.device)
    padded = merged(x, lengths)
    if any(t[:, cut:].count_nonzero() for t in padded):
        raise ValueError("Nonzero padded activations")
    report["padding"] = proof.gaps(short, first(padded), limit)
    del merged
    reader = wave.convert(teacher)
    wave.load_adaptation(reader, values)
    report["reader"] = proof.gaps(actual, wave.merge(reader)(x), 0)
    return report


def check():
    plan = job.design()
    path = job.frozen()
    values = torch.load(path, map_location="cpu", weights_only=True)
    torch.manual_seed(plan["checks"]["seed"])
    signals = torch.randn(2, plan["checks"]["frames"] * 320) * torch.tensor([[0.003], [0.075]])
    state = proof.pretrained()
    teacher = wave.GatedContext.from_ssl(state)
    frontend = proof.stem(state)
    with torch.inference_mode():
        x = frontend.features(signals)[0].half().float()
    errors = compare(teacher, values, x, plan["checks"]["student_atol"])
    return {
        "fit": sha(job.FIT),
        "model": sha(Path("src/adaptive_s2s/gated_wave.py")),
        "replay": sha(Path("scripts/v6_gated_replay.py")),
        "parity": sha(proof.PARITY),
        "weights": digest(path),
        "parameters": sum(p.numel() for p in values.values()),
        "precision": "stem_fp16_context_cpu_fp32",
        "signals": list(signals.shape),
        "max_errors": errors,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    torch.set_num_threads(1)
    config = parser.parse_args()
    result = check()
    if config.verify:
        if committed(CHECK) != result:
            raise ValueError("Adapted output changed")
    else:
        write_once(CHECK, result)
    print(result["max_errors"], digest(CHECK), flush=True)
