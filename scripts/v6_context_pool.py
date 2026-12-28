from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from scripts import v6_chunk_listener as study
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

bank = study.bank
previous = study.previous
digest = bank.digest
sha = previous.sha
SPEC = study.job.PLAN.with_name("speaker_view_plan.json")
PLAN = json.loads(SPEC.read_bytes())
INPUTS = SPEC.with_name("speaker_view_inputs.json")
FIT = SPEC.with_name("speaker_view_fit.json")
PRED = SPEC.with_name("speaker_view_predictions.json")
OUT = SPEC.with_name("speaker_view_test.json")
ROOT = study.job.ROOT / "speaker_views"
LAYERS = ("early", "middle")
DEV = bank.DEV


def require(split, build):
    if split not in (DEV, *bank.DOMAINS):
        raise ValueError("Unknown evaluation split")
    if split != DEV and (not FIT.is_file() or set(committed(FIT)["models"]) != set(PLAN["views"])):
        raise ValueError("Every development selection must be frozen")
    if build and ((INPUTS.exists() or FIT.exists()) if split == DEV else PRED.exists()):
        raise ValueError("Speaker features already sealed")


def protocol():
    config = PLAN["extraction"]
    if (
        committed(SPEC) != PLAN
        or config["layers"] != [4, 8, 12]
        or config["chunk"] != "adapted_only"
        or config["anchor"] != previous.bank.SMALL
        or config["second"] != ["wide_delta", "continued_delta"]
        or config["subspace"] != "last"
        or any(len(keys) != 5 or keys[0] != "small" for keys in PLAN["views"].values())
        or set(PLAN["widths"]) != {k for views in PLAN["views"].values() for k in views}
    ):
        raise ValueError("Unrecognized study parameters")
    return config


@torch.inference_mode()
def intermediate(encoder, frames, ticks, expected):
    bank.validate_vectors(expected, len(ticks))
    pieces = bank.sequences(frames, ticks)
    values = {layer: np.empty_like(expected) for layer in LAYERS}
    for ids in bank.ordered(ticks, bank.BATCH):
        x = pad_sequence(
            [torch.from_numpy(pieces[i].astype(np.float32)) for i in ids],
            batch_first=True,
        )
        lengths = bank.valid_ticks(ticks[ids]) * 4
        valid = torch.from_numpy(lengths)
        states = encoder(x, valid)
        if len(states) != 3:
            raise ValueError("Three contextual representations required")
        mask = torch.arange(x.size(1))[None, :] < valid[:, None]
        for layer, output in zip((*LAYERS, "final"), states, strict=True):
            if (
                output.shape != (*x.shape[:2], 768)
                or output.dtype != torch.float32
                or not torch.isfinite(output).all()
            ):
                raise ValueError("Invalid context output")
            pooled = bank.src.features.pool(output[mask].numpy(), lengths)
            if layer == "final":
                if not np.array_equal(pooled, expected[ids]):
                    raise ValueError("Final layer changed while collecting earlier layers")
            else:
                values[layer][ids] = pooled
    return values


def read_part(path, meta, n, build):
    values = bank.block(path, meta, build)
    if values is None:
        return None
    if set(values) != set(LAYERS):
        raise ValueError("Incomplete earlier layer bank")
    return {k: bank.validate_vectors(values[k], n) for k in LAYERS}


def pinned(split):
    current = study.stamp("adapted", split)
    if split == DEV:
        record = committed(bank.FIT)["heads"]["adapted"]
        old = committed(previous.FIT)
        source = record["inputs"]
    else:
        source = committed(bank.PRED)["arrays"]["adapted"][split]["inputs"]
        old = committed(previous.PRED)["arrays"]
    if source != current:
        raise ValueError("Acoustic source no longer matches listener inputs")
    branches = {}
    for arm in PLAN["extraction"]["second"]:
        file = previous.path_for(arm, split)
        expected = old[arm]["inputs"]["development"] if split == DEV else old[arm][split]["vectors"]
        if digest(file) != expected:
            raise ValueError("Changed complementary speech bank")
        branches[arm] = expected
    return {
        "reader": sha(Path(__file__)),
        "plan": sha(SPEC),
        "original": current,
        "anchored": previous.prior_sha(split),
        "second": branches,
        "domain": split,
        "selected": None if split == DEV else sha(FIT),
    }


def source_blocks(split):
    path = bank.branch_path("adapted", split)
    original = json.loads(path.with_suffix(".json").read_bytes())["inputs"]
    if original["device"] != "cpu":
        raise ValueError("Only the original CPU path may be replayed")
    return original["blocks"], bank.signature(split) | {"device": "cpu"}


def replay_frames(split, load, ready, stamp, group, ids, ticks, lo, hi, block, final):
    metadata = stamp | {
        "start": lo,
        "n": hi - lo,
        "group": group,
        "ids": bank.italy.key(ids[lo:hi]),
        "ticks": bank.src.array_hash(ticks[lo:hi]),
    }
    key = f"{group}.{lo:05d}.npz"
    root = bank.ROOT / split / "parts"
    original = root / "adapted" / key
    if digest(original) != block["sha"]:
        raise ValueError("Changed reference block")
    old = bank.block(original, metadata | {"branch": "adapted"}, False)
    if not np.array_equal(final, old["values"]) or old["hash"].tobytes().hex() != block["frames"]:
        raise ValueError("Pooled rows are misaligned")
    source = load(lo, hi) if ready else bank.block(root / "stem" / key, metadata, False)["features"]
    if bank.src.array_hash(source) != block["frames"]:
        raise ValueError("Different acoustic frames")
    return source


def readout(split, final, signature, build, seconds):
    start = time.monotonic()
    blocks, stamp = source_blocks(split)
    outputs = {k: np.empty_like(final) for k in LAYERS}
    files = []
    offset = 0
    encoder = None
    with bank.panel(split) as groups:
        for group, (ready, (ids, ticks, load)) in enumerate(groups):
            if len(ids) != len(ticks) or len(ids) != len(set(ids)):
                raise ValueError("Unmatched speech identities")
            for lo in range(0, len(ticks), bank.BLOCK):
                hi = min(lo + bank.BLOCK, len(ticks))
                span = slice(offset, offset + hi - lo)
                block = blocks[len(files)]
                meta = signature | {"start": offset, "rows": hi - lo, "block": block}
                path = ROOT / split / f"{offset:05d}.npz"
                values = read_part(path, meta, hi - lo, build)
                if values is None:
                    if seconds is not None and time.monotonic() - start >= seconds:
                        print("paused", split, offset, flush=True)
                        return None
                    if encoder is None:
                        encoder = bank.runtime.build(True).eval().context
                    frames = replay_frames(
                        split, load, ready, stamp, group, ids, ticks, lo, hi, block, final[span]
                    )
                    actual = intermediate(encoder, frames, ticks[lo:hi], final[span])
                    bank.save(path, meta, actual)
                    values = read_part(path, meta, hi - lo, False)
                    if not all(np.array_equal(actual[k], values[k]) for k in LAYERS):
                        raise ValueError("Pooling reload error")
                    print(
                        split, span.stop, len(final), round(time.monotonic() - start, 2), flush=True
                    )
                for layer in LAYERS:
                    outputs[layer][span] = values[layer]
                offset = span.stop
                files.append(digest(path))
    if len(files) != len(blocks) or offset != len(final):
        raise ValueError("Missing speech blocks")
    return outputs, files


def sources(split, build=False, seconds=None):
    require(split, build)
    config = protocol()
    if seconds is not None and seconds <= 0:
        raise ValueError("Nonpositive runtime limit")
    meta = pinned(split)
    final, device = bank.load_vectors("adapted", split)
    if device != "cpu":
        raise ValueError("Different context device")
    capture = readout(split, final, meta, build, seconds)
    if capture is None:
        return None
    views, files = capture
    views["final"] = final
    views["small"] = bank.src.read(config["anchor"], split, meta["anchored"])
    for arm in config["second"]:
        joined = previous.vectors(arm, split, False)
        views[arm] = previous.bank.subspace(joined, config["subspace"])
    if set(views) != set(PLAN["widths"]) or pinned(split) != meta:
        raise ValueError("Changed speech view inventory")
    hashes = {}
    for name, x in views.items():
        if (
            x.shape != (len(final), PLAN["widths"][name])
            or x.dtype != np.float32
            or not np.isfinite(x).all()
        ):
            raise ValueError("Bad pooled view")
        hashes[name] = bank.src.array_hash(x)
    require(split, build)
    return views, {"inputs": meta, "rows": len(final), "arrays": hashes, "parts": files}


def development():
    values, actual = sources(DEV)
    if committed(INPUTS) != actual:
        raise ValueError("Changed development receipt")
    return values


def main(command, seconds):
    if command == "verify":
        values = development()
        print("verified", digest(INPUTS), len(values["final"]))
        return
    result = sources(command, True, seconds)
    if result is None:
        return
    _, record = result
    if command == DEV:
        write_once(INPUTS, record)
    print("complete", command, record["rows"], len(record["parts"]), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("command", choices=(DEV, "verify", *bank.DOMAINS))
    cli.add_argument("--seconds", type=int)
    torch.set_num_threads(1)
    args = cli.parse_args()
    main(args.command, args.seconds)
