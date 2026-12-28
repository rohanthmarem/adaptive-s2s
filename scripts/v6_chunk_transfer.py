import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from scripts import v6_chunk_check as parity
from scripts import v6_chunk_features as chunk
from scripts import v6_innovation_bank as bank
from scripts import v6_innovation_polish as polish
from scripts import v6_surrey_capture as surrey
from scripts.v6_cache import digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed

PLAN = chunk.job.PLAN.with_name("chunk_transfer_plan.json")
DESIGN = json.loads(PLAN.read_bytes())
CFG = DESIGN["features"]
ROOT = chunk.job.ROOT / "transfer"
FEATURES = PLAN.with_name("chunk_transfer_features.json")
PRED = PLAN.with_name("chunk_transfer_predictions.json")
RESULT = PLAN.with_name("chunk_transfer_test.json")


def wave_id(waves):
    return polish.identity(
        [hashlib.sha256(x.astype("<f4", copy=False).tobytes()).hexdigest() for x in waves]
    )


def complete(waves):
    if not waves or any(
        w.dtype != np.float32 or w.ndim != 1 or not np.isfinite(w).all() for w in waves
    ):
        raise ValueError("Invalid mono audio")
    ticks = chunk.valid_ticks(np.asarray([len(w) // 1280 for w in waves]))
    return [w[: 1280 * n] for w, n in zip(waves, ticks, strict=True)], ticks


@torch.inference_mode()
def encode(context, pieces):
    if (
        context.training
        or not pieces
        or any(
            x.ndim != 2
            or x.dtype != np.float16
            or x.shape[1] != 512
            or len(x) % 4
            or not np.isfinite(x).all()
            for x in pieces
        )
    ):
        raise ValueError("Expected finite frames of complete frozen ticks")
    lengths = chunk.valid_ticks(np.asarray([len(x) // 4 for x in pieces]))
    edges = {int(lengths.argmin()), int(lengths.argmax())}
    if len(lengths) > 1 and len(edges) == 1:
        edges.add(len(lengths) - 1)
    discrepancy = 0.0
    ordered = [None] * len(lengths)
    for ids in chunk.ordered(lengths, CFG["batch"]):
        x = pad_sequence([torch.from_numpy(pieces[i]).float() for i in ids], batch_first=True)
        taps = context(x, torch.from_numpy(lengths[ids] * 4))
        if len(taps) != 3 or any(
            t.shape != (*x.shape[:2], 768) or t.dtype != torch.float32 or not t.isfinite().all()
            for t in taps
        ):
            raise ValueError("Malformed acoustic features")
        for j, i in enumerate(ids):
            ticks = int(lengths[i])
            if i in edges:
                actual = parity.rolling(context, x[j : j + 1, : ticks * 4])
                expected = tuple(t[j : j + 1, : ticks * 4] for t in taps)
                discrepancy = max(discrepancy, parity.distance(expected, actual))
                if discrepancy > CFG["tolerance"]:
                    raise ValueError(f"Batch and stream diverged {discrepancy}")
            h = taps[-1][j, : ticks * 4].reshape(ticks, 4, 768).mean(1)
            ordered[i] = h.half().numpy()
    states = np.concatenate(ordered)
    if not np.isfinite(states).all():
        raise ValueError("Tick exceeds storage range")
    return states, discrepancy


def audit(block, n):
    if set(block) != {"states", "lengths", "parity"}:
        raise ValueError("Unexpected block fields")
    x, lengths, error = block["states"], block["lengths"], block["parity"]
    if (
        not np.array_equal(chunk.valid_ticks(lengths), n)
        or x.shape != (int(n.sum()), 768)
        or x.dtype != np.float16
        or not np.isfinite(x).all()
        or error.shape != ()
        or not 0 <= float(error) <= CFG["tolerance"]
    ):
        raise ValueError("Changed tick grid, hidden states or stream agreement")
    return float(error)


def concatenate(anchor, context):
    if (
        anchor.ndim != 2
        or context.ndim != 2
        or anchor.shape != (len(context), 640)
        or context.shape[1] != 1536
        or not len(anchor)
        or not np.isfinite(anchor).all()
        or not np.isfinite(context).all()
    ):
        raise ValueError("Expected matched 320- and 768-channel moments")
    return np.concatenate((anchor.reshape(-1, 2, 320), context.reshape(-1, 2, 768)), 2).reshape(
        -1, 2176
    )


def signature(corpus):
    if (
        committed(PLAN) != DESIGN
        or corpus not in DESIGN["corpora"]
        or DESIGN["arms"] != list(chunk.ARMS)
        or CFG["batch"] != chunk.BATCH
        or CFG["block"] != chunk.BLOCK
        or DESIGN["anchor"] != bank.SMALL
        or (CFG["samples"], CFG["frames"], CFG["rate"]) != (1280, 4, surrey.SAMPLE_SIZE)
    ):
        raise ValueError("Unknown transfer recipe")
    for name, expected in DESIGN["inputs"].items():
        if sha(PLAN.with_name(name)) != expected:
            raise ValueError("Changed transfer reference")
    return {
        "plan": digest(PLAN),
        "corpus": corpus,
        "encoder": chunk.signature(chunk.DEV),
        "reader": {
            p: sha(Path("scripts") / (p + ".py"))
            for p in (
                "v6_chunk_transfer",
                "v6_chunk_check",
                "v6_surrey_capture",
                "v6_innovation_bank",
                "v6_innovation_polish",
            )
        },
        "numpy": np.__version__,
    }


def grid(corpus):
    if corpus == "surrey":
        lock = committed(surrey.FEATURES)
        info = surrey.raw_info()
        if lock["pcm"] != info["pcm"] or any(lock[k] != v for k, v in surrey.source_info().items()):
            raise ValueError("Different Surrey inputs")
        return chunk.valid_ticks(np.asarray(info["samples"]) // 1280)
    if corpus != "polish":
        raise ValueError("Unregistered language")
    proof = committed(polish.PANEL)
    if len(polish.checked()) != proof["clips"]:
        raise ValueError("Missing folds")
    with np.load(bank.verified(bank.RAW), allow_pickle=False) as f:
        n = f["lengths"]
    if np.any(n % 4) or sum(n.tolist()) != 4 * proof["ticks"]:
        raise ValueError("Polish frame count mismatch")
    return chunk.valid_ticks(n // 4)


def source(corpus, ticks):
    if corpus == "surrey":
        waves = surrey.speech()
        if surrey.wave_receipt(waves, len(ticks)) != surrey.raw_info():
            raise ValueError("Surrey speech changed")
    elif corpus == "polish":
        waves = polish.read()
    else:
        raise ValueError("Unknown speech corpus")
    complete_waves, counts = complete(waves)
    if not np.array_equal(ticks, counts):
        raise ValueError("Differing acoustic lengths")
    return complete_waves


def file(corpus, arm):
    if corpus not in DESIGN["corpora"] or arm not in DESIGN["arms"]:
        raise ValueError("Unregistered arm")
    return ROOT / corpus / (arm + ".npz")


def parts(corpus, branch, meta, ticks):
    if branch not in chunk.BRANCHES or len(ticks) != DESIGN[corpus]["size"]:
        raise ValueError("Incomplete transfer batch")
    for start in range(0, len(ticks), chunk.BLOCK):
        chunk_id = f"{start:05d}.npz"
        local = ticks[start : start + chunk.BLOCK]
        origin = meta | {"start": start, "lengths": local.tolist()}
        stem = ROOT / corpus / "stem" / chunk_id
        path = ROOT / corpus / branch / chunk_id
        yield start, local, origin, stem, path


def anchor(corpus, ticks):
    if corpus == "polish":
        if (
            digest(bank.verified(bank.SMALL))
            != committed(bank.job.PLAN.with_name("innovation_predictions.json"))["items"][
                bank.SMALL
            ]["bank"]
        ):
            raise ValueError("Different Polish anchor")
        return bank.read(bank.SMALL)
    location = surrey.feature(bank.SMALL)
    if digest(location) != committed(surrey.FEATURES)["features"][bank.SMALL]["sha"]:
        raise ValueError("Different Surrey anchor")
    with np.load(location, allow_pickle=False) as f:
        surrey.audit(bank.SMALL, f, surrey.raw_info()["samples"])
        if not np.array_equal(f["lengths"], ticks):
            raise ValueError("Misaligned anchor ticks")
        return f["states"]


def read_stem(path, identity, waves, model):
    key = identity | {"pcm": wave_id(waves)}
    stem = chunk.block(path, key, True)
    lengths = np.asarray(identity["lengths"])
    if stem is None:
        values = chunk.convolve(waves, lengths, model.stem, "cpu")
        save(path, key, {"values": values})
        stem = chunk.block(path, key, False)
    if set(stem) != {"values"}:
        raise ValueError("Unexpected feature fields")
    return chunk.sequences(stem["values"], lengths)


def merged(corpus, branch, identity, ticks):
    parts_list = []
    meta = []
    for start, n, origin, stem, location in parts(corpus, branch, identity, ticks):
        info = origin | {
            "branch": branch,
            "stem": digest(stem),
            "marker": digest(stem.with_suffix(".json")),
        }
        block = chunk.block(location, info, False)
        err = audit(block, n)
        meta.append(
            {
                "part": start,
                "sha": digest(location),
                "source": info["stem"],
                "marker": info["marker"],
                "error": err,
            }
        )
        parts_list.append(
            block["states"] if corpus == "surrey" else bank.moments(block["states"], n)
        )
    return np.concatenate(parts_list), meta


def materialize(corpus, branch, write):
    identity = signature(corpus)
    ticks = grid(corpus)
    base = anchor(corpus, ticks)
    states, files = merged(corpus, branch, identity, ticks)
    fused = np.column_stack((base, states)) if corpus == "surrey" else concatenate(base, states)
    receipt = {}
    for arm, values in ((branch, states), (branch + "_fused", fused)):
        name = file(corpus, arm)
        stamp = identity | {"arm": arm, "parts": files}
        expected = {"lengths": ticks, "states": values}
        if write:
            surrey.store_once(name, stamp, lambda data=expected: data)
        actual = chunk.block(name, stamp, False)
        if set(expected) != set(actual) or any(
            actual[k].dtype != v.dtype or not np.array_equal(actual[k], v)
            for k, v in expected.items()
        ):
            raise ValueError("Feature bank drift")
        receipt[arm] = {
            "sha": digest(name),
            "marker": digest(name.with_suffix(".json")),
            "ticks": int(ticks.sum()),
            "shape": list(values.shape),
            "stream_error": max(p["error"] for p in files),
        }
    return receipt


@torch.inference_mode()
def extract(corpus, branch, seconds):
    if FEATURES.exists() or branch not in chunk.BRANCHES or not 0 < seconds <= 3600:
        raise ValueError("Invalid or sealed extraction")
    start_time = time.monotonic()
    identity = signature(corpus)
    ticks = grid(corpus)
    waves = source(corpus, ticks)
    model = chunk.runtime.build(branch == "adapted").eval()
    for start, local, origin, stem, location in parts(corpus, branch, identity, ticks):
        if time.monotonic() - start_time >= seconds:
            print("paused", corpus, branch, start, flush=True)
            return
        stop = start + len(local)
        pieces = read_stem(stem, origin, waves[start:stop], model)
        info = origin | {
            "branch": branch,
            "stem": digest(stem),
            "marker": digest(stem.with_suffix(".json")),
        }
        block = chunk.block(location, info, True)
        if block is None:
            states, error = encode(model.context, pieces)
            block = {"states": states, "lengths": local, "parity": np.asarray(error)}
            audit(block, local)
            save(location, info, block)
        print(
            corpus,
            branch,
            stop,
            len(ticks),
            audit(block, local),
            round(time.monotonic() - start_time, 2),
            flush=True,
        )
    del model, waves
    if signature(corpus) != identity:
        raise ValueError("Input change during extraction")
    print("checked", materialize(corpus, branch, True))


def ledger():
    data = {}
    for corpus in DESIGN["corpora"]:
        data[corpus] = {}
        for branch in chunk.BRANCHES:
            data[corpus].update(materialize(corpus, branch, False))
    return {"plan": digest(PLAN), "reader": digest(Path(__file__)), "banks": data}


def verify():
    proof = committed(FEATURES)
    if proof != ledger():
        raise ValueError("Changed cross-language inputs")
    return proof


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=[*DESIGN["corpora"], "seal", "verify"])
    cli.add_argument("branch", nargs="?", choices=chunk.BRANCHES)
    cli.add_argument("--seconds", type=int, default=2400)
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.action in DESIGN["corpora"]:
        extract(args.action, args.branch, args.seconds)
    elif args.action == "seal":
        write_once(FEATURES, ledger())
        print(digest(FEATURES))
    else:
        verify()
        print("verified", digest(FEATURES))
