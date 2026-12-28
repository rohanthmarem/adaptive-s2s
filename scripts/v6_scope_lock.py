import argparse
import hashlib
import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from scripts import run_v6_scope as runner
from scripts import v6_scope_cues as cues
from scripts import v6_scope_gpu as job
from scripts import v6_scope_source as source
from scripts import v6_scope_worlds as worlds
from scripts.v6_cache import cached, digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as signature
from scripts.v6_rav_ratings_data import committed

LOCK = runner.DESIGN.with_name("scope_inference_predictions.json")
ROOT = runner.ROOT / "predictions"
BATCH = 12


def identity(values):
    key = hashlib.sha256(json.dumps([values.dtype.str, values.shape]).encode())
    key.update(values.tobytes())
    return key.hexdigest()


def arms(plan):
    design = plan["evaluation"]
    names = [design["primary"], *design["controls"]]
    if set(names) != set(cues.speech.ARMS) | {
        "text",
        "muted",
        "shuffled",
        "reversed",
        "swap",
    } or len(set(names)) != len(names):
        raise ValueError("Evaluation arms changed")
    return names


def condition(arm):
    if arm not in (*cues.speech.ARMS, "text", "muted", "shuffled", "reversed", "swap"):
        raise ValueError("Unknown intervention")
    return "text" if arm == "text" else "salience"


def labels(ids, width):
    if len(ids) != 3 or len(set(ids)) != 3 or min(ids) < 0 or max(ids) >= width:
        raise ValueError("Unexpected alternatives")


def check(data, n, choices):
    if set(data) != {"token", "abc", "vocabulary"} or n <= 0:
        raise ValueError("Incomplete or contaminated language output")
    vocab = data["vocabulary"]
    if vocab.shape != (1,) or vocab.dtype != np.int64:
        raise ValueError("Unknown output width")
    labels(choices, vocab[0])
    token = data["token"]
    scores = data["abc"]
    if (
        token.shape != (n,)
        or token.dtype != np.int64
        or token.min() < 0
        or token.max() >= vocab[0]
        or scores.shape != (n, 3)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Invalid prediction archive")
    winner = np.asarray(choices)[scores.argmax(1)]
    if np.any(np.isin(token, choices) & (token != winner)):
        raise ValueError("Inconsistent greedy or forced classification")


def retain(full, choices):
    if (
        full.ndim != 2
        or not full.numel()
        or full.dtype != torch.float32
        or not torch.isfinite(full).all()
    ):
        raise ValueError("Invalid full vocabulary predictions")
    labels(choices, full.size(1))
    return {
        "abc": full[:, choices].detach().cpu().numpy(),
        "token": full.argmax(1).cpu().numpy(),
        "vocabulary": np.array([full.size(1)], np.int64),
    }


@torch.inference_mode()
def infer(model, bridge, ids, evidence, choices):
    if ids.ndim != 2 or ids.dtype != np.int32 or not ids.size:
        raise ValueError("Invalid prompt batch")
    cues.check(evidence, np.ones(len(ids), bool))
    batches = []
    for first in range(0, len(ids), BATCH):
        span = slice(first, first + BATCH)
        logits = job.scores(
            model, torch.as_tensor(ids[span]).long(), bridge, torch.as_tensor(evidence[span])
        )
        batches.append(retain(logits, choices))
    if len({int(v["vocabulary"][0]) for v in batches}) != 1:
        raise ValueError("Output width changed mid-run")
    result = {k: np.concatenate([b[k] for b in batches]) for k in ("token", "abc")}
    result["vocabulary"] = batches[0]["vocabulary"]
    check(result, len(ids), choices)
    return result


def panel(plan):
    cfg = plan["frozen"]
    vocab = runner.tokenizer(plan)
    inputs = {}
    for name in source.COHORTS:
        words = source.transcript(name)
        ids = worlds.render(words, vocab, cfg)
        vectors = cues.sealed(name)
        if set(vectors) != set(arms(plan)) | {"valid"} or len(vectors["valid"]) != len(words):
            raise ValueError("Unmatched vectors or input rows")
        for arm in arms(plan):
            cues.check(vectors[arm], vectors["valid"])
        inputs[name] = (ids, vectors)
    return inputs


def meta():
    return {
        "training": signature(runner.SEAL),
        "inputs": signature(cues.OUTPUT),
        "panel": signature(source.PANEL),
        "plan": signature(runner.DESIGN),
        "module": signature(Path("scripts/v6_scope_lock.py")),
        "gpu": signature(runner.TRAINER),
        "runner": signature(runner.RUNNER),
        "precision": "cpu_float32",
        "batch": BATCH,
        "torch": str(torch.__version__),
    }


def schedule(plan, data):
    stamp = meta()
    for arm in arms(plan):
        for name, (ids, vectors) in data.items():
            path = ROOT / arm / (name + ".npz")
            marker = stamp | {
                "arm": arm,
                "part": name,
                "condition": condition(arm),
                "tokens": identity(ids),
                "cues": identity(vectors[arm]),
            }
            yield path, marker, ids, vectors[arm]


def read(path, marker, choices, n):
    if path.is_symlink() or path.with_suffix(".json").is_symlink() or not cached(path, marker):
        raise ValueError("Missing or changed predictions")
    with np.load(path, allow_pickle=False) as saved:
        data = dict(saved)
    check(data, n, choices)
    return data


def capture(seconds):
    if LOCK.exists() or seconds < 1:
        raise ValueError("Invalid runtime or already frozen")
    start = time.monotonic()
    plan = runner.spec()
    ckpt = runner.sealed()
    inputs = panel(plan)
    choices = plan["frozen"]["choices"]

    @lru_cache(maxsize=1)
    def base():
        return job.language(plan, local=True)

    @lru_cache(maxsize=1)
    def pair(key):
        return job.restore(base(), ckpt / (key + ".pt"), plan, key)

    for path, marker, ids, vectors in schedule(plan, inputs):
        if not path.exists() and not path.with_suffix(".json").exists():
            if time.monotonic() - start >= seconds:
                print("Paused", marker["arm"], marker["part"], flush=True)
                return
            adapter, project = pair(marker["condition"])
            with adapter.connected(base()):
                result = infer(base(), project, ids, vectors, choices)
            save(path, marker, result)
        read(path, marker, choices, len(ids))
        print(
            marker["arm"], marker["part"], len(ids), round(time.monotonic() - start, 2), flush=True
        )
    print("Complete", flush=True)


def ledger():
    plan = runner.spec()
    runner.sealed()
    inputs = panel(plan)
    archive = {}
    rows = {}
    vocab = set()
    for path, marker, ids, _ in schedule(plan, inputs):
        result = read(path, marker, plan["frozen"]["choices"], len(ids))
        vocab.add(int(result["vocabulary"][0]))
        archive[marker["arm"], marker["part"]] = result
        rows[path.relative_to(ROOT).as_posix()] = {
            "digest": digest(path),
            "marker": digest(path.with_suffix(".json")),
            "rows": len(ids),
        }
    if len(vocab) != 1:
        raise ValueError("Inconsistent vocabulary")
    proof = meta() | {
        "vocabulary": vocab.pop(),
        "files": rows,
        "rows": sum(v["rows"] for v in rows.values()),
    }
    return proof, archive, inputs


def locked():
    receipt = committed(LOCK)
    actual, archive, inputs = ledger()
    if receipt != actual:
        raise ValueError("Prediction seal no longer matches")
    return archive, inputs


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("inputs", "capture", "seal", "verify"))
    cli.add_argument("--seconds", type=int, default=1800)
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.action == "inputs":
        for name, (ids, vectors) in panel(runner.spec()).items():
            print(name, ids.shape, len(vectors) - 1, identity(ids))
    elif args.action == "capture":
        capture(args.seconds)
    else:
        if args.action == "seal":
            receipt, _, _ = ledger()
            write_once(LOCK, receipt)
            print(receipt["rows"], len(receipt["files"]))
        else:
            locked()
        print(digest(LOCK))


if __name__ == "__main__":
    main()
