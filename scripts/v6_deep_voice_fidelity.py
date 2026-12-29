from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from adaptive_s2s import deep_voice as deep
from adaptive_s2s import gated_wave as wave
from adaptive_s2s import voice_directions as vectors
from scripts import run_v6_deep_voice as job
from scripts import v6_gated_compat as proof
from scripts.v6_cache import digest
from scripts.v6_gated_replay import replay
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed

SPEC = job.PLAN.with_name("deep_directional_plan.json")
PLAN = json.loads(SPEC.read_bytes())
FAILED = SPEC.with_name("deep_voice_raw_stop.json")
MATH = SPEC.with_name("deep_voice_float64.json")
CHECK = SPEC.with_name("deep_directional_check.json")
CORE = Path("src/adaptive_s2s/voice_directions.py")
RUNNER = Path("scripts/v6_deep_voice_fidelity.py")
RULES = PLAN["checks"]
EXACT = frozenset(RULES["exact"])
METHODS = frozenset(RULES["methods"])
MEASURES = ("raw", "relative", "output", "angle")


def protocol():
    expected = job.data.bank.guard()["checks"]
    prior = committed(FAILED)
    design = committed(SPEC)
    views = design["views"]
    if (
        design != PLAN
        or any(sha(Path(k)) != v for k, v in design["pins"].items())
        or prior["checks"] != expected
        or prior["original"]["status"] != "failed_before_any_pool"
        or prior["original"]["max"] <= expected["student_atol"]
        or design["original"] != FAILED.name
        or design["adapters"] != job.FIT.name
        or design["model"] != job.PLAN.name
        or design["inputs"]
        != {
            **expected,
            "generator": "original_synthetic_waveforms",
            "levels": [0.003, 0.075],
            "rate": 16000,
            "frames_per_tick": 4,
            "layer_cut": 16,
            "hidden": 1024,
            "arms": list(job.gpu.ARMS),
        }
        or tuple(views["lower"] + views["unit"]) != vectors.TAPS
        or tuple(job.gpu.GEOMETRY.taps) != vectors.TAPS
        or views["small_floor"] != vectors.FLOOR
        or EXACT != {"reader", "low", "reset", "future", "split"}
        or METHODS != EXACT | {"merged", "prefix", "stream", "padding"}
        or RULES["raw_fp32_required_taps"] != [8, 16, 20]
        or RULES["relative_floor"] != vectors.FLOOR
        or RULES["unit_length_atol"] != 1e-6
        or any(
            RULES[k] != expected["student_atol"]
            for k in (
                "raw_double_atol",
                "raw_fp32_atol",
                "raw_fp32_max_relative_frame_norm",
                "output_fp32_atol",
                "unit_max_frame_l2",
            )
        )
    ):
        raise ValueError("Changed directional protocol")
    return design


def bounds(name, dtype, measure, i):
    if name in EXACT:
        return 0.0
    if measure == "raw":
        if dtype == torch.float64:
            return RULES["raw_double_atol"]
        return RULES["raw_fp32_atol"] if i < 3 else math.inf
    if measure == "relative":
        return RULES["raw_fp32_max_relative_frame_norm"]
    if measure == "angle":
        return 0.0 if i < 2 else RULES["unit_max_frame_l2"]
    return RULES["output_fp32_atol"]


def validate_method(name, fields, dtype):
    if (
        dtype not in (torch.float64, torch.float32)
        or name not in METHODS
        or set(fields) != set(MEASURES)
    ):
        raise ValueError("Unregistered precision or comparison")
    taps = 2 if name == "low" else 4
    for field, values in fields.items():
        if len(values) != taps:
            raise ValueError("Missing tap")
        for i, gap in enumerate(values):
            if (
                type(gap) is not float
                or not math.isfinite(gap)
                or not 0 <= gap <= bounds(name, dtype, field, i)
            ):
                raise ValueError(f"{name} {field} {vectors.TAPS[i]} exceeds limit with {gap}")
    if fields["output"][:2] != fields["raw"][:2]:
        raise ValueError("Lower taps changed")


def project(x):
    y = vectors.direction(x)
    length = y.double().norm(dim=-1)
    present = x.abs().amax(dim=-1) > 0
    if not (length - present.double()).abs().max() <= RULES["unit_length_atol"]:
        raise ValueError("Non-unit speech direction")
    return y


def metrics(name, reference, actual):
    if not reference or len(actual) != len(reference):
        raise ValueError("Incompatible representation count")
    dtype = reference[0].dtype
    fields = {k: [] for k in MEASURES}
    for i, (a, b) in enumerate(zip(reference, actual, strict=True)):
        if (
            a.ndim != 3
            or not a.numel()
            or a.shape != b.shape
            or a.dtype != dtype
            or b.dtype != dtype
        ):
            raise ValueError("Inconsistent frames")
        diff = (a.double() - b.double()).abs()
        fields["raw"].append(float((a - b).abs().max()))
        scale = a.double().norm(dim=-1).clamp_min(vectors.FLOOR)
        fields["relative"].append(float((diff.norm(dim=-1) / scale).max()))
        if i >= 2:
            diff = (project(a).double() - project(b).double()).abs()
        fields["output"].append(float(diff.max()) if i >= 2 else fields["raw"][-1])
        fields["angle"].append(float(diff.norm(dim=-1).max()) if i >= 2 else 0.0)
    validate_method(name, fields, dtype)
    return fields


def raw_pass(raw):
    return all(max(v) <= RULES["raw_fp32_atol"] for v in raw.values())


def validate(report, dtype):
    if set(report) != {*MEASURES, "raw_pass"} or any(set(report[k]) != METHODS for k in MEASURES):
        raise ValueError("Incomplete speech comparison")
    for method in METHODS:
        validate_method(method, {k: report[k][method] for k in MEASURES}, dtype)
    if report["raw_pass"] is not raw_pass(report["raw"]):
        raise ValueError("Incorrect raw tolerance result")


@torch.inference_mode()
def compare(teacher, base, values, x):
    if (
        x.ndim != 3
        or x.shape[1] < 8
        or x.shape[1] % 4
        or x.dtype not in (torch.float32, torch.float64)
    ):
        raise ValueError("Require at least two complete ticks at registered precision")
    if any(not torch.count_nonzero(p) for name, p in values.items() if name.endswith("up.weight")):
        raise ValueError("Zero acoustic update")
    cut_layer = teacher.shape.taps[-3]

    def fresh():
        net = deep.extend(teacher, base, cut_layer)
        wave.load_adaptation(net, values)
        return net.requires_grad_(False).eval().to(dtype=x.dtype)

    report = {k: {} for k in MEASURES}

    def record(key, a, b):
        for field, errors in metrics(key, a, b).items():
            report[field][key] = errors

    model = fresh()
    lengths = torch.full((len(x),), x.shape[1], device=x.device, dtype=torch.long)
    low, tail = deep.split(model, cut_layer)
    initial = low(x, lengths)
    high = tail(initial[-1], deep.attention(low, initial[-1], lengths))
    record("split", (*initial, *high), model(x, lengths))
    del low, tail
    expected = model(x)
    merged = wave.merge(model)
    actual = merged(x)
    record("merged", expected, actual)
    stream = replay(merged, x)
    record("stream", actual, stream)
    record("reset", stream, replay(merged, x))
    cut = x.shape[1] // 8 * 4

    def first(xs):
        return [t[:, :cut] for t in xs]

    prefix = first(actual)
    changed = x.clone()
    changed[:, cut:] = 0
    record("future", prefix, first(merged(changed)))
    record("prefix", prefix, merged(x[:, :cut]))
    padded = merged(x, torch.full_like(lengths, cut))
    if any(t[:, cut:].count_nonzero() for t in padded):
        raise ValueError("Nonzero padded states")
    record("padding", prefix, first(padded))
    del model, merged
    reader = fresh()
    low, _ = deep.split(reader, cut_layer)
    record("low", actual[:2], wave.merge(low)(x))
    record("reader", actual, wave.merge(reader)(x))
    report["raw_pass"] = raw_pass(report["raw"])
    validate(report, x.dtype)
    return report


def traces():
    paths = [
        SPEC,
        FAILED,
        job.PLAN,
        job.FIT,
        CORE,
        RUNNER,
        Path("src/adaptive_s2s/deep_voice.py"),
        Path("scripts/v6_deep_voice_check.py"),
        Path("scripts/v6_gated_replay.py"),
    ]
    return {str(p): sha(p) for p in paths}


def signed(path):
    record = committed(path)
    is_math = path == MATH
    dtype = torch.float64 if is_math else torch.float32
    if (
        path not in (MATH, CHECK)
        or record["sources"] != traces()
        or record["precision"] != str(dtype)
        or record["signals"] != [2, PLAN["inputs"]["frames"] * 320]
        or record["tolerance"] != PLAN["inputs"]["student_atol"]
        or set(record["reports"]) != set(job.gpu.ARMS)
        or record["prior"] != (sha(FAILED) if is_math else sha(MATH))
        or record["fit"] != sha(job.FIT)
    ):
        raise ValueError("Stale precision evidence")
    for result in record["reports"].values():
        validate(result, dtype)
    return record


def accepted():
    protocol()
    math_report = signed(MATH)
    deploy = signed(CHECK)
    if deploy["prefix"] != math_report["prefix"]:
        raise ValueError("Different acoustic prefixes")
    return deploy


@torch.inference_mode()
def check(dtype):
    design = protocol()
    folder = job.frozen()
    config = design["inputs"]
    path = job.data.prior.frozen()
    prefix = digest(path)
    prior = FAILED
    if dtype == torch.float32:
        if signed(MATH)["prefix"] != prefix:
            raise ValueError("Expected independently checked prefix")
        prior = MATH
    source = traces()
    base = torch.load(path, map_location="cpu", weights_only=True)
    torch.manual_seed(config["seed"])
    signals = torch.randn(2, config["frames"] * 320) * torch.tensor(config["levels"])[:, None]
    state = proof.pretrained()
    teacher = wave.GatedContext.from_ssl(state, job.gpu.GEOMETRY)
    x = proof.stem(state).features(signals)[0].half().to(dtype=dtype)
    del state
    reports = {}
    for tag in job.gpu.ARMS:
        values = torch.load(folder / f"{tag}.pt", map_location="cpu", weights_only=True)
        reports[tag] = compare(teacher, base, values, x)
        r = reports[tag]
        print(tag, str(dtype), r["raw_pass"], r["raw"]["merged"], r["angle"]["stream"], flush=True)
    if source != traces() or digest(path) != prefix:
        raise ValueError("Acoustic sources changed during replay")
    return {
        "sources": source,
        "signals": list(signals.shape),
        "precision": str(dtype),
        "prefix": prefix,
        "prior": sha(prior),
        "tolerance": config["student_atol"],
        "fit": sha(job.FIT),
        "reports": reports,
    }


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
