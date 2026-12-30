from __future__ import annotations

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from adaptive_s2s import polyglot as poly
from adaptive_s2s import polyglot_mel as mel
from adaptive_s2s.listener_reference import pool
from scripts import v6_polyglot_inputs as inputs
from scripts import v6_polyglot_parity as parity
from scripts import v6_polyglot_precision as precise
from scripts.v6_cache import cached, digest, save

SPEC = inputs.PLAN
ROOT = inputs.ROOT / "pool"
INPUTS = SPEC.with_name("polyglot_features.json")
FIT = SPEC.with_name("polyglot_fit.json")
PRED = SPEC.with_name("polyglot_predictions.json")
OUT = SPEC.with_name("polyglot_test.json")
BRANCHES = ("raw", "poly")
DEV = "development"
SHARED = ("small", "wide_delta", "wf4", "wf8", "wf12", "wf16")
DEFAULT = poly.Geometry()
NAMES = SHARED + tuple(f"{arm}{i}" for arm in BRANCHES for i in DEFAULT.taps)


def fidelity(proof, limits):
    if (
        proof["cpu_threads"] != 1
        or proof["mkldnn"] is not False
        or proof["signals"] != limits["signals"]
        or proof["ticks"] != limits["ticks"]
    ):
        raise ValueError("Changed reference geometry or CPU dispatch")
    values = proof["max_errors"]

    def valid(num, cap):
        return type(num) in (float, int) and 0 <= num <= cap

    def taps(row, cap):
        if (
            not isinstance(row, list)
            or len(row) != len(DEFAULT.taps)
            or not all(valid(v, cap) for v in row)
        ):
            raise ValueError("Whisper block equality check failed")

    paths = {"raw_float32", "adapted_float32", "raw_float64", "adapted_float64"}
    if set(values) != paths | {"frontend", "teacher", "teacher_padding"}:
        raise ValueError("Incomplete numerical checks")
    front = values["frontend"]
    if set(front) != {"future", "reset", "reference", "online"} or any(
        not valid(v, 0 if k in ("future", "reset") else limits["logmel_abs"])
        for k, v in front.items()
    ):
        raise ValueError("Whisper frontend equality check failed")
    for key in ("teacher", "teacher_padding"):
        taps(values[key], limits["offline_float32_abs"])
    fixed = {"future", "reset", "reload"}
    for name in paths:
        rows = values[name]
        if set(rows) != fixed | {"prefix", "merged", "padding", "online", "split"}:
            raise ValueError("Incomplete cached attention validation")
        for key, row in rows.items():
            limit = limits["merged_float32_abs" if key == "merged" else "stream_float32_abs"]
            if name.endswith("64"):
                limit = limits["atol_double"]
            taps(row, 0 if key in fixed else limit)


def validated_dispatch(proof, limits, protocol):
    seeds = {str(limits["seed"]), str(protocol["extra_seed"])}
    if (
        protocol["study"] != "polyglot_stream_cpu64"
        or protocol["lineage"]["settings"] != limits
        or len(seeds) != 2
        or proof["dispatch"] != "float64_with_float32_taps"
        or set(proof["panels"]) != seeds
    ):
        raise ValueError("Unregistered multilingual verification panel")
    oracle_limits = limits | {"offline_float32_abs": limits["atol_double"]}
    for record in proof["panels"].values():
        branches = {"raw", "adapted"}
        if set(record) != branches | {"frontend", "teacher", "teacher_padding"}:
            raise ValueError("Missing calibration checks")
        checks = {k: values for k, values in record.items() if k not in branches}
        for branch in branches:
            values = record[branch]
            if set(values) != {"internal", "interface"}:
                raise ValueError("Missing native or interface comparison")
            checks[branch + "_float64"] = values["internal"]
            checks[branch + "_float32"] = values["interface"]
        fidelity(proof | {"max_errors": checks}, oracle_limits)


def validate(data, rows, geometry=DEFAULT):
    if (
        rows <= 0
        or set(data) != {f"{a}{k}" for a in BRANCHES for k in geometry.taps}
        or any(
            not isinstance(v, np.ndarray)
            or v.shape != (rows, geometry.width * 2)
            or v.dtype != np.float32
            or not np.isfinite(v).all()
            for v in data.values()
        )
    ):
        raise ValueError("Invalid pooled Whisper features")


@torch.inference_mode()
def encode(models, frontend, waves, ticks, batches):
    if set(models) != set(BRANCHES):
        raise ValueError("Need both causal models")
    g = models["raw"].shape
    if any(
        m.shape != g or m.training or not m.causal or any(p.requires_grad for p in m.parameters())
        for m in models.values()
    ):
        raise ValueError("Unfrozen, mismatched or noncausal encoder")
    parts = mel.unpack(mel.pack(frontend, waves, ticks), ticks)
    rows = len(parts)
    values = {
        f"{name}{k}": np.empty((rows, g.width * 2), np.float32) for name in models for k in g.taps
    }
    done = np.zeros(rows, bool)
    for ix in batches(ticks):
        if (
            ix.ndim != 1
            or ix.dtype.kind not in "iu"
            or not len(ix)
            or ix.min() < 0
            or ix.max() >= rows
            or len(np.unique(ix)) != len(ix)
            or done[ix].any()
        ):
            raise ValueError("Invalid or repeated row index")
        x = pad_sequence([torch.from_numpy(parts[i]).float() for i in ix], batch_first=True)
        counts = ticks[ix]
        n = torch.from_numpy(counts)
        steps = x.shape[1] // 2
        mask = torch.arange(steps)[None] < 4 * n[:, None]
        for name, model in models.items():
            for k, state in zip(g.taps, model(x, n), strict=True):
                if (
                    state.shape != (len(ix), steps, g.width)
                    or state.dtype != torch.float32
                    or state[~mask].count_nonzero()
                ):
                    raise ValueError("Unexpected Whisper output or padding")
                values[f"{name}{k}"][ix] = pool(state[mask].numpy(), counts * 4)
        done[ix] = True
    if not done.all():
        raise ValueError("Missing recordings")
    validate(values, rows, g)
    return values


def block(path, stamp, rows, geometry=DEFAULT, builder=None):
    marker = path.with_suffix(".json")
    if path.is_symlink() or marker.is_symlink():
        raise ValueError("Expected ordinary files")
    expected = None
    if not path.exists() and not marker.exists() and builder is not None:
        expected = builder()
        validate(expected, rows, geometry)
        save(path, stamp, expected)
    if not cached(path, stamp):
        raise ValueError("Missing or changed Whisper block")
    with np.load(path, allow_pickle=False) as z:
        result = dict(z)
    validate(result, rows, geometry)
    if expected is not None and any(not np.array_equal(x, result[k]) for k, x in expected.items()):
        raise ValueError("Whisper feature write failed")
    return result


def design(split, build):
    from scripts import run_v6_polyglot as job
    from scripts import v6_gated_pool as gated

    plan, pins = inputs.guard()
    gated.protocol()
    sha, committed = gated.sha, gated.committed
    if (
        split not in (DEV, *gated.audio.DOMAINS)
        or gated.DEV != DEV
        or (build and (INPUTS.exists() if split == DEV else PRED.exists()))
    ):
        raise ValueError("Unknown split or closed feature stage")
    if split != DEV and (
        not FIT.is_file() or set(committed(FIT)["models"]) != set(plan["readout"]["arms"])
    ):
        raise ValueError("Lock all coefficients before external capture")
    check = committed(precise.OUT)
    validated_dispatch(check, plan["parity"], committed(precise.SPEC))
    expected = pins | {str(path): sha(path) for path in (job.FIT, *precise.SOURCES)}
    if (
        check["pins"] != expected
        or check["torch"] != str(torch.__version__)
        or torch.get_num_threads() != 1
        or torch.backends.mkldnn.enabled
    ):
        raise ValueError("Stale parity or unexpected dispatch")
    prior = committed(gated.INPUTS) if split == DEV else committed(gated.PRED)["sources"][split]
    reference = gated.stamp(split, "wf")
    if prior["parts"]["wf"]["inputs"] != reference:
        raise ValueError("Mismatched comparison input provenance")
    sources = [
        precise.OUT,
        Path("scripts/v6_polyglot_pool.py"),
        Path("scripts/v6_polyglot_gpu.py"),
        Path("scripts/run_v6_polyglot.py"),
        Path("src/adaptive_s2s/polyglot.py"),
        Path("src/adaptive_s2s/chunk_teacher.py"),
        Path("src/adaptive_s2s/listener_reference.py"),
        Path("scripts/v6_gated_pool.py"),
        gated.INPUTS if split == DEV else gated.PRED,
    ]
    return (
        plan,
        prior,
        {
            "pins": expected | {str(p): sha(p) for p in sources},
            "split": split,
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "reference": reference,
        },
    )


def load_models(plan):
    from scripts import run_v6_polyglot as job

    cfg = plan["backbone"]
    frontend = inputs.frontend(inputs.BASE / inputs.MEL, cfg["files"][inputs.MEL])
    weights = job.parameters(job.frozen(), plan)
    teacher = parity.trainer.base(inputs.BASE / "model.safetensors", cfg)
    if teacher.shape != DEFAULT:
        raise ValueError("Unexpected architecture")
    models = {
        key: precise.build(teacher, state) for key, state in (("raw", None), ("poly", weights))
    }
    return models, frontend


def collect(split, build=False, seconds=None):
    from scripts import v6_gated_pool as gated

    started = monotonic()
    plan, original, stamp = design(split, build)
    models = None
    parts = {}
    count = original["rows"]
    values = {
        f"{k}{i}": np.empty((count, DEFAULT.width * 2), np.float32)
        for k in BRANCHES
        for i in DEFAULT.taps
    }
    offset = 0
    directory = ROOT / split
    step = gated.LIMITS["samples"]
    with gated.recordings(split) as groups:
        for index, (names, ticks, load) in enumerate(groups):
            if not len(names) or len(set(names)) != len(ticks) or len(ticks) != len(names):
                raise ValueError("Mismatched or repeated recordings")
            for i in range(0, len(names), step):
                end = min(len(names), i + step)
                counts = gated.audio.valid_ticks(ticks[i:end])
                rows = end - i
                meta = stamp | {
                    "rows": gated.audio.italy.key(names[i:end]),
                    "ticks": counts.tolist(),
                    "offset": offset,
                    "group": index,
                }
                dst = directory / f"{offset:05d}.npz"
                if offset + rows > count:
                    raise ValueError("Extra Whisper rows")
                if (
                    not dst.exists()
                    and build
                    and seconds is not None
                    and monotonic() - started >= seconds
                ):
                    print("Paused", split, offset, flush=True)
                    return None

                def compute(a=i, b=end, n=counts, read=load, first=offset):
                    nonlocal models
                    if models is None:
                        models = load_models(plan)
                    encoders, frontend = models
                    result = encode(encoders, frontend, read(a, b), n, gated.batches)
                    print(split, first + len(n), round(monotonic() - started, 2), flush=True)
                    return result

                data = block(dst, meta, rows, builder=compute if build else None)
                for k, v in data.items():
                    values[k][offset : offset + rows] = v
                parts[dst.name] = digest(dst)
                offset += rows
    if (
        offset != count
        or {x.name for x in directory.iterdir()}
        != set(parts) | {Path(k).with_suffix(".json").name for k in parts}
        or design(split, build)[2] != stamp
    ):
        raise ValueError("Missing or changed listening inputs")
    validate(values, count)
    return values, {"inputs": stamp, "parts": parts, "rows": count}


def combine(split):
    from scripts import v6_gated_pool as gated

    old = (
        gated.committed(gated.INPUTS)
        if split == DEV
        else gated.committed(gated.PRED)["sources"][split]
    )
    base, source = gated.existing.sources(split)
    if source != old["original"]:
        raise ValueError("Original feature lineage changed")
    views = {k: base[k] for k in SHARED[:2]}
    del base
    wf, provenance = gated.collect(split, "wf")
    if provenance != old["parts"]["wf"]:
        raise ValueError("Changed WavLM evidence")
    views.update(wf)
    hashes = {k: gated.audio.src.array_hash(v) for k, v in views.items()}
    if set(views) != set(SHARED) or any(v != old["hashes"][k] for k, v in hashes.items()):
        raise ValueError("Unmatched baseline arrays")
    extra, record = collect(split)
    if set(extra) & set(views) or record["rows"] != old["rows"]:
        raise ValueError("Turn population changed")
    hashes.update({k: gated.audio.src.array_hash(v) for k, v in extra.items()})
    views.update(extra)
    return views, record | {"hashes": hashes}


def development():
    from scripts.v6_rav_ratings_data import committed

    data, receipt = combine(DEV)
    if committed(INPUTS) != receipt:
        raise ValueError("Changed development features")
    return data


def main():
    from scripts import v6_gated_pool as gated
    from scripts.v6_nv_hold import write_once

    cli = argparse.ArgumentParser()
    cli.add_argument("split", choices=[DEV, *gated.audio.DOMAINS, "seal", "verify"])
    cli.add_argument("--seconds", type=int, default=1200)
    args = cli.parse_args()
    parity.native_cpu()
    if args.split == "verify":
        print("Verified", len(development()["small"]), digest(INPUTS))
    elif args.split == "seal":
        design(DEV, True)
        _, report = combine(DEV)
        write_once(INPUTS, report)
        print("Locked", report["rows"], digest(INPUTS))
    elif args.seconds > 0:
        collect(args.split, True, args.seconds)
    else:
        cli.error("Expected a positive capture budget")


if __name__ == "__main__":
    main()
