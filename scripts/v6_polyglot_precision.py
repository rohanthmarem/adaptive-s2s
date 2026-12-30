from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn

from adaptive_s2s import polyglot as poly
from scripts import v6_polyglot_parity as prior
from scripts.v6_cache import digest

SPEC = prior.inputs.PLAN.with_name("polyglot_precision_plan.json")
OUT = SPEC.with_name("polyglot_precision.json")
HERE = Path("scripts/v6_polyglot_precision.py")
SOURCES = (
    HERE,
    SPEC,
    Path("scripts/v6_polyglot_parity.py"),
    Path("src/adaptive_s2s/polyglot.py"),
    Path("src/adaptive_s2s/chunk_teacher.py"),
)


class Interface(nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core = core.requires_grad_(False).eval()
        self.shape = core.shape
        self.causal = core.causal
        self.eval()

    def _ingest(self, x):
        if (
            self.training
            or self.core.training
            or x.device.type != "cpu"
            or x.dtype != torch.float32
            or self.core.conv1.weight.dtype != torch.float64
            or x.requires_grad
            or torch.is_autocast_enabled("cpu")
            or not torch.isfinite(x).all()
        ):
            raise ValueError("Expected finite CPU float32 features and a frozen double encoder")
        return x.double()

    @staticmethod
    def _finish(taps):
        rows = tuple(x.float() for x in taps)
        if not all(x.dtype == torch.float64 for x in taps) or not all(
            x.isfinite().all() for x in rows
        ):
            raise ValueError("Invalid double precision activations or float output overflow")
        return rows

    def forward(self, x, lengths=None):
        return self._finish(self.core(self._ingest(x), lengths))

    def step(self, x, state=None):
        taps, new = self.core.step(self._ingest(x), state)
        return self._finish(taps), new


def _candidate(teacher, values):
    if (
        teacher.causal
        or teacher.training
        or any(
            p.device.type != "cpu" or p.requires_grad or p.dtype != torch.float32
            for p in teacher.parameters()
        )
    ):
        raise ValueError("Expected frozen CPU float32 reference weights")
    return prior.student(deepcopy(teacher), values).double()


def build(teacher, values):
    return Interface(poly.merge(_candidate(teacher, values)))


@torch.inference_mode()
def compare(teacher, values, x, rule):
    original = _candidate(teacher, values)
    unmerged = original(x.double())
    merged = Interface(poly.merge(original))
    limit = rule["stream_float32_abs"]
    y = merged(x)
    checks = {
        "merged": prior.gaps(tuple(v.float() for v in unmerged), y, rule["merged_float32_abs"])
    }
    split = x.size(1) // 16 * 8
    prefix = tuple(v[:, : split // 2] for v in y)
    changed = x.clone()
    changed[:, split:] = 0
    checks["future"] = prior.gaps(prefix, tuple(v[:, : split // 2] for v in merged(changed)), 0)
    checks["prefix"] = prior.gaps(prefix, merged(x[:, :split]), limit)
    checks["padding"] = prior.padded(merged, x, limit)
    serial = prior.online(merged, x, 1)
    checks["online"] = prior.gaps(y, serial, limit)
    checks["split"] = prior.gaps(serial, prior.online(merged, x, 3), limit)
    checks["reset"] = prior.gaps(serial, prior.online(merged, x, 1), 0)
    del merged, original
    checks["reload"] = prior.gaps(y, build(teacher, values)(x), 0)
    double = prior.compare(deepcopy(teacher), values, x, torch.float64, rule)
    return {"interface": checks, "internal": double}


@torch.inference_mode()
def assess(teacher, values, config, frontend, plan, protocol):
    import transformers

    rule = plan["parity"]
    if protocol["lineage"]["settings"] != rule or protocol["study"] != "polyglot_stream_cpu64":
        raise ValueError("Mismatched verification protocol")
    result = {}
    for seed in (rule["seed"], protocol["extra_seed"]):
        torch.manual_seed(seed)
        x, front = prior.signals(frontend, rule | {"seed": seed})
        stored = x.half().float()
        high = deepcopy(teacher).double()
        bound = rule["atol_double"]
        errors = {
            "frontend": front,
            "teacher": prior.reference(high, config, x.double(), bound),
            "teacher_padding": prior.padded(high, stored.double(), bound),
        }
        del high
        for key, state in (("raw", None), ("adapted", values)):
            print("Checking", seed, key, flush=True)
            errors[key] = compare(teacher, state, stored, rule)
        result[str(seed)] = errors
    return {
        "dispatch": "float64_with_float32_taps",
        "panels": result,
        "cpu_threads": torch.get_num_threads(),
        "mkldnn": torch.backends.mkldnn.enabled,
        "signals": len(x),
        "ticks": x.size(1) // 8,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
    }


def check():
    from scripts import run_v6_polyglot as job
    from scripts.v6_prosem import committed as sha
    from scripts.v6_rav_ratings_data import committed

    inputs = prior.inputs
    plan, files = inputs.guard()
    files.update({str(p): sha(p) for p in (job.FIT, *SOURCES)})
    spec = committed(SPEC)
    weights = job.frozen()
    if digest(weights) != spec["lineage"]["training"]:
        raise ValueError("Changed adapter checkpoint")
    values = job.parameters(weights, plan)
    base = plan["backbone"]
    cfg = inputs.BASE / "config.json"
    if digest(cfg) != base["files"][cfg.name]["sha256"]:
        raise ValueError("Changed Whisper configuration")
    teacher = prior.trainer.base(inputs.BASE / "model.safetensors", base)
    frontend = inputs.frontend(inputs.BASE / inputs.MEL, base["files"][inputs.MEL])
    result = assess(teacher, values, json.loads(cfg.read_bytes()), frontend, plan, spec)
    return result | {"pins": files}


def main():
    from scripts.v6_nv_hold import write_once
    from scripts.v6_rav_ratings_data import committed

    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    prior.native_cpu()
    proof = check()
    if args.verify:
        if proof != committed(OUT):
            raise ValueError("Changed multilingual CPU parity")
    else:
        write_once(OUT, proof)
    print("Verified" if args.verify else "Locked", digest(OUT), list(proof["panels"]))


if __name__ == "__main__":
    main()
