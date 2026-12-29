from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from scripts import v6_persian_pool as encoder
from scripts import v6_synthetic_voice_data as data
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

HERE = Path("scripts/v6_synthetic_voice_pool.py")
STAGES = {"development": data.PARTS[:2], "test": data.PARTS[2:]}
GROUPS = tuple(encoder.GROUPS)


def ordered(blocks, group, n):
    if group not in GROUPS or n <= 0:
        raise ValueError("Unknown encoder or empty selection")
    out = {k: np.empty((n, d), np.float32) for k, d in encoder.GROUPS[group].items()}
    seen = np.zeros(n, bool)
    for ids, values in blocks:
        if (
            ids.dtype != np.int32
            or ids.ndim != 1
            or len(ids) == 0
            or ids.min() < 0
            or ids.max() >= n
            or len(set(ids)) != len(ids)
            or seen[ids].any()
        ):
            raise ValueError("Inconsistent recording positions")
        encoder.validate(group, values, len(ids))
        for key, x in values.items():
            out[key][ids] = x
        seen[ids] = True
    if not seen.all():
        raise ValueError("Missing recordings")
    return out


def require(stage, group, build):
    if stage not in STAGES or group not in GROUPS:
        raise ValueError("Unknown feature request")
    if not data.receipt("inputs_" + stage).is_file():
        raise ValueError("Missing recorded inputs")
    if stage == "test" and not data.receipt("fit").is_file():
        raise ValueError("Fit delivery heads before testing")
    if build and (
        data.receipt("features_" + stage).exists()
        or data.receipt("fit" if stage == "development" else "predictions").exists()
    ):
        raise ValueError("Stage already sealed")


def extract(waves, ticks, group, models):
    if group == "old":
        return encoder.legacy.front_end(waves, ticks, models)
    stem, context = models
    bank = encoder.pool
    frames = bank.audio.convolve(waves, ticks, stem, "cpu", bank.LIMITS["batch"])
    return encoder.encode_turns(context, frames, ticks, group)


def signature(stage, group):
    return {
        "stage": stage,
        "group": group,
        "source": data.ps.committed(HERE),
        "design": data.ps.committed(data.PLAN),
        "inputs": data.ps.committed(data.receipt("inputs_" + stage)),
        "legacy": encoder.legacy.signature(),
        "gated": encoder.transfer.evidence("raw" if group == "old" else group),
    }


def source(stage, part):
    if stage not in STAGES or part not in STAGES[stage]:
        raise ValueError("Input from a different partition")
    record = committed(data.receipt("inputs_" + stage))[part]
    marker, meta, ticks = data.source(part)
    if (
        marker != record["stamp"]
        or 2 * meta["pairs"] != record["clips"]
        or ticks.sum() != record["ticks"]
        or ticks.max() != record["max_ticks"]
    ):
        raise ValueError("Changed recording manifest")
    return record, ticks


@torch.inference_mode()
def group_features(stage, group, plan, deadline=None, keep=False):
    require(stage, group, deadline is not None)
    marker = signature(stage, group)
    models = None
    records = {}
    material = {}
    for part in STAGES[stage]:
        record, ticks = source(stage, part)
        count = record["clips"]
        hashes = []
        blocks = []
        if count != 2 * plan["split"][part]:
            raise ValueError("Changed recording count")
        for j, sha in enumerate(record["blocks"]):
            path = data.ROOT / "features" / part / group / f"{j:04d}.npz"
            ids, local, waves = data.signals(part, record, j, ticks, plan["recordings_per_block"])
            meta = marker | {"part": part, "block": j, "sha": sha}
            new = not path.exists() and not path.with_suffix(".json").exists()
            if new and deadline is not None:
                if time.monotonic() >= deadline:
                    print("paused", part, group, j, len(record["blocks"]), flush=True)
                    return None
                if models is None:
                    models = encoder.network(group)

            def build(samples=waves, durations=local, net=models):
                return extract(samples, durations, group, net)

            values, check = encoder.packet(
                path, group, len(ids), meta, build if deadline is not None else None
            )
            blocks.append((ids, values))
            hashes.append(check)
            if new:
                print(part, group, j + 1, len(record["blocks"]), flush=True)
        aligned = ordered(blocks, group, count)
        if keep:
            material[part] = aligned
        records[part] = hashes
    if signature(stage, group) != marker:
        raise ValueError("Encoder changed during measurement")
    return {"source": marker, "blocks": records}, material


def assemble(stage, keep=False):
    plan = data.protocol()
    members = {}
    gathered = {part: {} for part in STAGES[stage]}
    for group in GROUPS:
        records, blocks = group_features(stage, group, plan, keep=keep)
        members[group] = records
        for part, views in blocks.items():
            if gathered[part].keys() & views.keys():
                raise ValueError("Feature names overlap")
            gathered[part].update(views)
    return members, gathered


def read(stage, keep=True):
    before = committed(data.receipt("features_" + stage))
    members, values = assemble(stage, keep)
    if before != members:
        raise ValueError("Sealed acoustic vectors changed")
    return values


def main(stage, mode, seconds):
    if mode in GROUPS:
        if not seconds or seconds < 1:
            raise ValueError("A time limit is required while extracting speech")
        result = group_features(stage, mode, data.protocol(), time.monotonic() + seconds)
        if result is not None:
            print("complete", stage, mode, flush=True)
        return
    if seconds is not None:
        raise ValueError("Time budget is only used for extraction")
    if mode == "seal":
        write_once(data.receipt("features_" + stage), assemble(stage)[0])
    elif mode == "verify":
        read(stage, False)
    else:
        raise ValueError("Unknown pooling step")
    print(mode, stage, *GROUPS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("mode", choices=(*GROUPS, "seal", "verify"))
    parser.add_argument("--seconds", type=int)
    args = parser.parse_args()
    main(args.stage, args.mode, args.seconds)
