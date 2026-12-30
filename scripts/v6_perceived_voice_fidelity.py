from __future__ import annotations

import argparse
from pathlib import Path

import torch

from adaptive_s2s import gated_wave as wave
from scripts import run_v6_perceived_voice as job
from scripts import v6_deep_voice_fidelity as numeric
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed

MATH = job.PLAN.with_name("perceived_voice_float64.json")
CHECK = job.PLAN.with_name("perceived_voice_float32.json")
ARMS = job.gpu.ARMS
ROOT = job.data.ROOT
SOURCES = [
    Path("scripts/v6_perceived_voice_fidelity.py"),
    Path("tests/test_v6_perceived_voice_fidelity.py"),
]


def protocol():
    rules = job.design()["checks"]
    original = numeric.protocol()
    if (
        rules["directions"] != original["checks"]
        or rules["signals"] != original["inputs"] | {"arms": list(ARMS)}
        or rules["precision"] != ["torch.float64", "torch.float32"]
        or job.gpu.old.GEOMETRY.taps != numeric.vectors.TAPS
    ):
        raise ValueError("Incompatible speech precision protocol")
    return rules


def traces():
    return {str(p): sha(p) for p in (job.PLAN, job.data.INPUTS, job.FIT, *SOURCES)}


def validate(data, dtype, sources, fit, prefix, prior):
    signal = numeric.PLAN["inputs"]
    expected = {
        "precision": str(dtype),
        "signals": [2, signal["frames"] * 320],
        "sources": sources,
        "fit": fit,
        "prefix": prefix,
        "prior": prior,
        "tolerance": signal["student_atol"],
    }
    if (
        dtype not in (torch.float64, torch.float32)
        or set(data) != set(expected) | {"reports"}
        or data != expected | {"reports": data["reports"]}
        or set(data["reports"]) != set(ARMS)
    ):
        raise ValueError("Incomplete or stale acoustic proof")
    for report in data["reports"].values():
        numeric.validate(report, dtype)


def signed(path):
    if path not in (MATH, CHECK):
        raise ValueError("Unexpected precision source")
    info = committed(path)
    before = job.FIT if path == MATH else MATH
    dtype = torch.float64 if path == MATH else torch.float32
    validate(
        info,
        dtype,
        traces(),
        sha(job.FIT),
        committed(job.data.INPUTS)["prefix"],
        sha(before),
    )
    return info


def accepted():
    protocol()
    signed(MATH)
    return signed(CHECK)


@torch.inference_mode()
def replay(teacher, base, weights, x):
    if set(weights) != set(ARMS):
        raise ValueError("All trained arms required")
    reports = {}
    for name in ARMS:
        reports[name] = r = numeric.compare(teacher, base, weights[name], x)
        print(
            name,
            str(x.dtype),
            r["raw_pass"],
            r["raw"]["merged"],
            r["angle"]["stream"],
            flush=True,
        )
    return reports


@torch.inference_mode()
def check(dtype):
    settings = protocol()["signals"]
    folder = job.frozen()
    path = job.data.old.prior.frozen()
    prefix = digest(path)
    prior = job.FIT
    if dtype == torch.float32:
        signed(MATH)
        prior = MATH
    before = traces()
    base = torch.load(path, map_location="cpu", weights_only=True)
    weights = {
        name: torch.load(folder / f"{name}.pt", map_location="cpu", weights_only=True)
        for name in ARMS
    }
    torch.manual_seed(settings["seed"])
    signals = (
        torch.randn(2, settings["frames"] * 320)
        * torch.tensor(settings["levels"])[:, None]
    )
    state = numeric.proof.pretrained()
    teacher = wave.GatedContext.from_ssl(state, job.gpu.old.GEOMETRY)
    x = numeric.proof.stem(state).features(signals)[0].half().to(dtype=dtype)
    del state
    reports = replay(teacher, base, weights, x)
    result = {
        "precision": str(dtype),
        "signals": list(signals.shape),
        "sources": before,
        "fit": sha(job.FIT),
        "prefix": prefix,
        "prior": sha(prior),
        "tolerance": settings["student_atol"],
        "reports": reports,
    }
    validate(result, dtype, traces(), sha(job.FIT), digest(path), sha(prior))
    return result


def main(precision, verify):
    torch.set_num_threads(1)
    mode = precision == "float64"
    path = MATH if mode else CHECK
    if not verify and path.exists():
        raise ValueError("Refuse repeated seal")
    result = check(torch.float64 if mode else torch.float32)
    if verify:
        if signed(path) != result:
            raise ValueError("Deep speech replay differs")
    else:
        write_once(path, result)
    print(path, digest(path), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("precision", choices=["float64", "float32"])
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    main(args.precision, args.verify)
