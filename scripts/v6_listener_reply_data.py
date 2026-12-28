import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch

from adaptive_s2s.affect_runtime import SAMPLES, load_model
from adaptive_s2s.fused_listener import FusedListener, Readout
from inkling_duplex.listener_slots import ListenerSlots
from scripts import v6_chunk_listener as study
from scripts import v6_fused_listener as live
from scripts import v6_prosem as ps
from scripts import v6_prosem_audio as audio
from scripts import v6_reply_corpus as corpus
from scripts import v6_reply_data as reply
from scripts import v6_reply_stream as stream
from scripts import v6_resolution_slots as prior
from scripts.v6_cache import digest, save

DESIGN = ps.RESULTS / "listener_reply_plan.json"
LOCK = ps.RESULTS / "listener_reply_slots.json"
ROOT = corpus.ROOT / "listener"
BRANCHES = {"adapted": ("compact", "anchor", "raw"), "converted": ("converted",)}
WIDTHS = {"compact": 8, "anchor": 8, "converted": 8, "raw": 1088}
CLOCK_LIMIT = 0.00004
TOLERANCE = 0.0004
BLOCK = 8


def design():
    plan = ps.checked(DESIGN, ps.committed(DESIGN))
    if (
        plan["pins"] != {name: ps.committed(ps.RESULTS / name) for name in plan["base"]}
        or plan["cohort"] != corpus.PLAN["cohort"]
        or plan["timing"]["tick_samples"] != SAMPLES
        or plan["primary"] != "compact"
        or plan["training"] != [*WIDTHS, "random", "timing"]
        or plan["acoustic"]["widths"] != WIDTHS | {"random": 8, "timing": 8}
    ):
        raise ValueError("Prior listener reply study changed")
    return plan


def head_keys(branch):
    if branch not in BRANCHES:
        raise ValueError("Unknown listener encoder")
    return BRANCHES[branch]


def path(split, arm):
    if split not in corpus.PLAN["cohort"] or arm not in WIDTHS:
        raise ValueError("Unknown speech tensor")
    return ROOT / "inputs" / f"{split}_{arm}.npz"


def original(stamp, split):
    entry = stamp["inputs"][split]["data"]["small"]
    values = audio.load(corpus.ROOT / "inputs" / entry["file"], entry["sha"])["small"]
    prior.check_slots(values, values, 320)
    return values


def check(arm, x, ref):
    prior.check_slots(x, ref, WIDTHS[arm])
    if arm == "raw":
        error = float(np.abs(x[:, :, :320] - ref[:, :, :320]).max())
        if not error <= TOLERANCE:
            raise ValueError("Raw listener slots no longer contain the anchor")
        return error
    if np.abs(x[:, :, :-4].mean(axis=2)).max() > 1e-5:
        raise ValueError("Uncentered cue logits")
    return 0.0


def aligned(arm, got, row):
    required = int((row[:, -3] > 0).sum())
    if got.shape != (1, required, WIDTHS[arm] + 4) or got.dtype != np.float32:
        raise ValueError("Lost a complete or partial audio slot")
    result = np.zeros((len(row), got.shape[-1]), np.float32)
    result[:required] = got[0]
    error = float(np.abs(result[:, -4:] - row[:, -4:]).max())
    if not error <= CLOCK_LIMIT:
        raise ValueError("Clock or signal quality changed")
    result[:, -4:] = row[:, -4:]
    return result, error


def extract(model, branch, wave, row):
    turn = model.stream()
    turn.push(wave)
    fields = {}
    gap = 0.0
    for arm in head_keys(branch):
        if arm == "anchor":
            ticks = turn.anchor_ticks()
        elif arm == "raw":
            ticks = turn.raw_ticks()
        else:
            ticks = turn.bridge_ticks()
        value = stream.slots(ticks, len(wave), WIDTHS[arm]).numpy()
        fields[arm], error = aligned(arm, value, row)
        gap = max(gap, error)
    return fields, gap


def shard(target, meta, branch, ref, build):
    fields = study.bank.block(target, meta, build)
    if fields is None:
        return None
    keys = head_keys(branch)
    if (
        set(fields) != {*keys, "clock"}
        or fields["clock"].shape != (1,)
        or fields["clock"].dtype != np.float32
        or not 0 <= float(fields["clock"][0]) <= CLOCK_LIMIT
    ):
        raise ValueError("Incomplete causal replay")
    for arm in keys:
        check(arm, fields[arm], ref)
    return fields


def readouts(arm):
    fit = study.fit
    if arm == live.ANCHOR:
        lock = study.committed(study.src.FIT)[arm]
        signature = fit.receipt(arm)
        case = fit.case
        heads = lock["heads"]["relative"]
    else:
        lock = study.committed(study.bank.FIT)["heads"][arm]
        signature = study.stamp(arm, study.bank.DEV)
        case = study.case
        heads = lock["cases"]["relative"]
    if signature != lock["inputs"]:
        raise ValueError("Development features changed")
    result = []
    hashes = []
    for seed, entry in zip(fit.CFG["seeds"], heads, strict=True):
        weights, meta = case(arm, seed, "relative", signature)
        head = fit.restore(weights, meta, "relative")
        sha = digest(weights)
        if arm == live.ANCHOR:
            expected = entry
        else:
            if sha != entry["file"]:
                raise ValueError("Changed fused readout")
            expected = entry["metrics"]
        if head.stats != expected:
            raise ValueError("Changed listener calibration")
        result.append(Readout(head.head, head.mean, head.std, head.stats["inverse_temperature"]))
        hashes.append(sha)
    return result, hashes


def build(branch, heads):
    head_keys(branch)
    if branch == "adapted":
        model = live.build()
        anchor = heads[live.ANCHOR]
    else:
        weights = study.src.resolution.language.checkpoint(live.ANCHOR)
        if digest(weights) != study.src.extraction(live.ANCHOR)["checkpoint"]:
            raise ValueError("Anchor checkpoint changed")
        base = load_model(torch.load(weights, map_location="cpu", weights_only=True))
        model = FusedListener(base, live.runtime.build(False))
        anchor = None
    return ListenerSlots(model, heads[f"{branch}_fused"], anchor)


def setup():
    plan = design()
    stamp = corpus.read("inputs")
    if stamp["dependencies"] != reply.dependencies() or stamp["folds"] != ps.digest(corpus.META):
        raise ValueError("Changed parent reply inputs")
    files = [
        DESIGN,
        study.bank.FIT,
        study.job.FIT,
        live.PLAN,
        Path("scripts/v6_listener_reply_data.py"),
        Path("scripts/v6_fused_listener.py"),
        Path("scripts/v6_reply_stream.py"),
        Path("scripts/v6_resolution_slots.py"),
        Path("src/adaptive_s2s/fused_listener.py"),
        Path("src/inkling_duplex/listener_slots.py"),
        Path("src/inkling_duplex/timed_bridge.py"),
        Path("scripts/v6_chunk_runtime.py"),
    ]
    source = {str(f): ps.committed(f) for f in files}
    heads = {}
    hashes = {}
    for arm in (live.ANCHOR, "adapted_fused", "converted_fused"):
        heads[arm], hashes[arm] = readouts(arm)
    meta = {
        "sources": source,
        "weights": hashes,
        "base": plan["pins"],
        "widths": WIDTHS,
        "anchor": study.src.extraction(live.ANCHOR)["checkpoint"],
    }
    return stamp, meta, heads


def clips(split, stamp, panel):
    waves = [reply.load_clip(Path(row["audio_path"])) for row in panel["clips"]]
    lengths = np.array([len(x) // SAMPLES for x in waves], np.int64)
    hashes = [hashlib.sha256(x.tobytes()).hexdigest() for x in waves]
    prior.identity(stamp["inputs"][split], panel, hashes, lengths)
    return waves


def process_block(model, branch, signals, rows):
    records = [extract(model, branch, x, row) for x, row in zip(signals, rows, strict=True)]
    clock = np.array([max(gap for _, gap in records)], np.float32)
    return {arm: np.stack([group[arm] for group, _ in records]) for arm in head_keys(branch)} | {
        "clock": clock
    }


@torch.inference_mode()
def prepare(branch, seconds):
    if LOCK.exists() or not 0 < seconds <= 7200:
        raise ValueError("Invalid budget or listener slots already sealed")
    start = time.monotonic()
    stamp, meta, heads = setup()
    model = None
    for split, panel in corpus.panels().items():
        ref = original(stamp, split)
        waves = clips(split, stamp, panel)
        for offset in range(0, len(ref), BLOCK):
            info = meta | {"split": split, "branch": branch, "start": offset}
            target = ROOT / "blocks" / branch / f"{split}.{offset}.npz"
            rows = ref[offset : offset + BLOCK]
            if shard(target, info, branch, rows, True) is not None:
                continue
            if time.monotonic() - start >= seconds:
                print("paused", branch, split, offset, flush=True)
                return
            if model is None:
                model = build(branch, heads)
            data = process_block(model, branch, waves[offset : offset + BLOCK], rows)
            save(target, info, data)
            shard(target, info, branch, rows, False)
            print(
                branch,
                split,
                offset + len(rows),
                len(ref),
                round(time.monotonic() - start, 2),
                flush=True,
            )
    if setup()[1] != meta:
        raise ValueError("Changed listener weights during extraction")
    print("complete", branch, flush=True)


def assemble(stamp, meta, split, branch):
    ref = original(stamp, split)
    contents = []
    for offset in range(0, len(ref), BLOCK):
        info = meta | {"split": split, "branch": branch, "start": offset}
        target = ROOT / "blocks" / branch / f"{split}.{offset}.npz"
        contents.append(shard(target, info, branch, ref[offset : offset + BLOCK], False))
    gap = max(float(data["clock"][0]) for data in contents)
    entries = {}
    for arm in head_keys(branch):
        values = np.concatenate([data[arm] for data in contents])
        raw_error = check(arm, values, ref)
        target = path(split, arm)
        sha = audio.publish(target, {"small": values})
        entries[arm] = {
            "file": target.name,
            "sha": sha,
            "shape": {"small": list(values.shape)},
            "anchor_error": raw_error,
            "clock_error": gap,
        }
    return entries


def seal():
    stamp, meta, _ = setup()
    parts = {}
    for split in corpus.PLAN["cohort"]:
        parts[split] = {}
        for branch in BRANCHES:
            parts[split].update(assemble(stamp, meta, split, branch))
    ps.write_json(LOCK, {"parts": parts, "metadata": meta})
    print(digest(LOCK), flush=True)


def verify():
    stamp, meta, _ = setup()
    record = ps.checked(LOCK, ps.committed(LOCK))
    if record["metadata"] != meta or set(record["parts"]) != set(corpus.PLAN["cohort"]):
        raise ValueError("Listener inputs changed")
    for split, entries in record["parts"].items():
        ref = original(stamp, split)
        if set(entries) != set(WIDTHS):
            raise ValueError("Incomplete listener comparison")
        for arm, entry in entries.items():
            target = path(split, arm)
            data = audio.load(target, entry["sha"])
            if (
                set(data) != {"small"}
                or target.name != entry["file"]
                or entry["shape"] != {"small": list(data["small"].shape)}
                or not 0 <= entry["clock_error"] <= CLOCK_LIMIT
                or check(arm, data["small"], ref) != entry["anchor_error"]
            ):
                raise ValueError("Changed native listener slots")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=[*BRANCHES, "seal", "verify"])
    parser.add_argument("--seconds", type=int, default=1800)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.mode == "verify":
        verify()
        print("verified", digest(LOCK))
    elif args.mode == "seal":
        seal()
    else:
        prepare(args.mode, args.seconds)
