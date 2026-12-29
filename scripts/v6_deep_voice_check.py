import argparse
from pathlib import Path

import torch

from adaptive_s2s import deep_voice as deep
from adaptive_s2s import gated_wave as wave
from scripts import run_v6_deep_voice as job
from scripts import v6_gated_compat as proof
from scripts.v6_cache import digest
from scripts.v6_gated_replay import replay
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed

CHECK = job.PLAN.with_name("deep_voice_check.json")


@torch.inference_mode()
def compare(teacher, base, values, x, limit):
    if x.ndim != 3 or x.shape[1] < 8 or x.shape[1] % 4:
        raise ValueError("Require at least two full ticks")
    cut_layer = teacher.shape.taps[-3]
    model = deep.extend(teacher, base, cut_layer).eval()
    wave.load_adaptation(model, values)
    if any(not torch.count_nonzero(p) for name, p in values.items() if name.endswith("up.weight")):
        raise ValueError("At least one projection received no update")
    low, tail = deep.split(model, cut_layer)
    length = torch.full((len(x),), x.shape[1], device=x.device, dtype=torch.long)
    taps = low(x, length)
    blocks = tail(taps[-1], deep.attention(low, taps[-1], length))
    whole = model(x, length)
    split_diff = proof.gaps((*taps, *blocks), whole, 0)
    del tail, low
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
    report["split"] = split_diff
    first_two = actual[:2]
    del model, merged
    reader = deep.extend(teacher, base, cut_layer).eval()
    wave.load_adaptation(reader, values)
    low, _ = deep.split(reader, cut_layer)
    report["low"] = proof.gaps(first_two, wave.merge(low)(x), 0)
    report["reader"] = proof.gaps(actual, wave.merge(reader)(x), 0)
    return report


def check():
    folder = job.frozen()
    config = job.data.bank.guard()["checks"]
    low = job.data.prior.frozen()
    base = torch.load(low, map_location="cpu", weights_only=True)
    torch.manual_seed(config["seed"])
    signals = torch.randn(2, config["frames"] * 320) * torch.tensor([[0.003], [0.075]])
    state = proof.pretrained()
    teacher = wave.GatedContext.from_ssl(state, job.gpu.GEOMETRY)
    frontend = proof.stem(state)
    with torch.inference_mode():
        x = frontend.features(signals)[0].half().float()
    errors = {}
    for tag in job.gpu.ARMS:
        path = folder / f"{tag}.pt"
        values = torch.load(path, map_location="cpu", weights_only=True)
        errors[tag] = compare(teacher, base, values, x, config["student_atol"])
    return {
        "fit": sha(job.FIT),
        "model": sha(Path("src/adaptive_s2s/deep_voice.py")),
        "verification": sha(Path("scripts/v6_deep_voice_check.py")),
        "shared": sha(Path("scripts/v6_gated_replay.py")),
        "prefix": digest(low),
        "signals": list(signals.shape),
        "tolerance": config["student_atol"],
        "precision": "stem_fp16_context_cpu_fp32",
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
