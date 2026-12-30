import hashlib

import numpy as np
import torch

from adaptive_s2s import polyglot_mel as mel
from adaptive_s2s.listener_reference import pool
from scripts import v6_polyglot_parity as parity
from scripts import v6_polyglot_pool as original
from scripts import v6_polyglot_precision as precise
from scripts.v6_polyglot_accelerated import Engine

SEEDS = (296109, 296110)
TICKS = (16, 9, 16, 8, 13, 4, 1, 14)
KEYS = tuple(f"{arm}{k}" for arm in ("raw", "poly") for k in (4, 8, 12))
LIMITS = {"internal": 1e-7, "interface": 0.003, "pooled": 0.003}


def packet(x):
    if x.shape != (2, 128, 80) or not np.isfinite(x).all():
        raise ValueError("Unexpected synthetic mel support")
    ticks = np.array(TICKS, np.int64)
    values = np.concatenate([x[i % 2, : 8 * n] for i, n in enumerate(ticks)])
    return {"ticks": ticks, "mel": values.astype(np.float16)}


def future(data):
    keep = np.concatenate([np.arange(n * 4) < (n // 2) * 4 for n in data["ticks"]])
    changed = data["mel"].copy()
    changed[~keep.repeat(2)] = 0
    return data | {"mel": changed}, keep


@torch.inference_mode()
def independent(models, data):
    result = {
        f"{name}{tap}": [] for name, model in models.items() for tap in model.shape.taps
    }
    for frames in mel.unpack(data, data["ticks"]):
        sample = torch.from_numpy(frames[None]).double()
        for name, model in models.items():
            for k, state in zip(model.shape.taps, model(sample), strict=True):
                result[f"{name}{k}"].append(state[0].numpy())
    return {k: np.concatenate(a) for k, a in result.items()}


def maximum(a, b, metric):
    if a.dtype != b.dtype or a.shape != b.shape or not a.size:
        raise ValueError("Changed tap geometry")
    error = float(np.max(np.abs(a - b)))
    if not 0 <= error <= LIMITS[metric]:
        raise ValueError(f"{metric} deviation {error} over limit")
    return error


def fingerprint(values):
    digest = hashlib.sha256()
    for k in sorted(values):
        digest.update(k.encode() + b"\0")
        digest.update(values[k].tobytes())
    return digest.hexdigest()


def compare(reference, engine, data):
    frames = engine.probe(data)
    pooled = engine.encode(data)
    changed, keep = future(data)
    shifted = engine.probe(changed)
    repeated = engine.probe(data)
    if any(x.keys() != reference.keys() for x in (frames, pooled, shifted, repeated)):
        raise ValueError("Missing or unexpected tap")
    if fingerprint(frames) != fingerprint(repeated):
        raise ValueError("Probe replay changed")
    errors = {}
    lengths = data["ticks"] * 4
    for k, truth in reference.items():
        values = frames[k]
        err = maximum(values, truth, "internal")
        if (
            shifted[k].shape != truth.shape
            or shifted[k][keep].tobytes() != values[keep].tobytes()
        ):
            raise ValueError("Future samples changed a causal prefix")
        target = truth.astype(np.float32)
        cast = values.astype(np.float32)
        if pooled[k].tobytes() != pool(cast, lengths).tobytes():
            raise ValueError("Mismatched FP32 pool from the same states")
        errors[k] = {
            "internal": err,
            "interface": maximum(cast, target, "interface"),
            "pooled": maximum(pooled[k], pool(target, lengths), "pooled"),
        }
    return errors


def audit(evidence):
    if set(evidence) != {str(seed) for seed in SEEDS}:
        raise ValueError("Expected both registered seeds")
    for taps in evidence.values():
        if set(taps) != set(KEYS):
            raise ValueError("Unexpected taps")
        for values in taps.values():
            if set(values) != set(LIMITS) or any(
                type(values[k]) not in (int, float) or not 0 <= values[k] <= bound
                for k, bound in LIMITS.items()
            ):
                raise ValueError("Encoder failed the portability limit")


def verify(record, plan, protocol):
    original.validated_dispatch(record["cpu"], plan["parity"], protocol)
    audit(record["gpu"])
    if (
        record["cpu"]["cpu_threads"] != 1
        or record["cpu"]["mkldnn"] is not False
        or record["ticks"] != list(TICKS)
        or record["replay"] is not True
        or record["reload"] is not True
        or record["future"] is not True
        or set(record["digests"]) != {str(s) for s in SEEDS}
        or any(
            len(x) != 64 or any(v not in "0123456789abcdef" for v in x)
            for x in record["digests"].values()
        )
    ):
        raise ValueError("Missing reference and reload evidence")


@torch.inference_mode()
def compare_devices(teacher, values, config, frontend, plan, protocol):
    cpu = precise.assess(teacher, values, config, frontend, plan, protocol)
    original.validated_dispatch(cpu, plan["parity"], protocol)
    if (plan["parity"]["seed"], protocol["extra_seed"]) != SEEDS:
        raise ValueError("Unexpected calibration seed")

    def build():
        return {
            "raw": precise.build(teacher, None).core,
            "poly": precise.build(teacher, values).core,
        }

    cases = {
        str(seed): packet(
            parity.signals(frontend, plan["parity"] | {"seed": seed})[0].numpy()
        )
        for seed in SEEDS
    }
    models = build()
    refs = {k: independent(models, data) for k, data in cases.items()}
    engine = Engine({k: m.cuda() for k, m in models.items()})
    evidence = {k: compare(refs[k], engine, data) for k, data in cases.items()}
    audit(evidence)
    digests = {k: fingerprint(engine.probe(data)) for k, data in cases.items()}
    del engine, models, refs
    engine = Engine({k: m.cuda() for k, m in build().items()})
    if any(fingerprint(engine.probe(data)) != digests[k] for k, data in cases.items()):
        raise ValueError("Freshly rebuilt causal model changed")
    record = {
        "cpu": cpu,
        "gpu": evidence,
        "ticks": list(TICKS),
        "digests": digests,
        "replay": True,
        "reload": True,
        "future": True,
    }
    verify(record, plan, protocol)
    return record, engine
