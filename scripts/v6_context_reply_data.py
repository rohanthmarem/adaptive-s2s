import argparse
import time
from pathlib import Path

import numpy as np
import torch

from adaptive_s2s.affect_runtime import SAMPLES, BridgeTicks
from scripts import v6_listener_reply_data as parent
from scripts import v6_reply_stream as stream
from scripts import v6_speaker_stream as replay
from scripts.v6_cache import digest, save

corpus = parent.corpus
ps = parent.ps
DESIGN = ps.RESULTS / "context_reply_plan.json"
LOCK = DESIGN.with_name("context_reply_slots.json")
ROOT = corpus.ROOT / "context"
BLOCK = 8
ANCHOR = 320
WIDTH = 1280
LIMITS = np.array([0.0004, 0.00004], np.float32)


class ContextSlots:
    def __init__(self, model):
        self.model = model

    def stream(self):
        return PrefixTurn(self.model.stream())


class PrefixTurn:
    def __init__(self, source):
        self.source = source
        self.rows = []

    @torch.inference_mode()
    def push(self, pcm):
        if (
            pcm.dtype != np.float32
            or pcm.ndim != 1
            or not len(pcm)
            or len(pcm) % SAMPLES
            or not np.isfinite(pcm).all()
        ):
            raise ValueError("Expected complete finite mono float32 ticks")
        for tick in pcm.reshape(-1, SAMPLES):
            self.source.push(tick)
            self.rows.append(
                torch.cat((self.source.last_anchor(), torch.from_numpy(self.source.vector())))
            )

    def bridge_ticks(self):
        if not self.rows:
            raise ValueError("No completed tick")
        _, energy, quality = self.source.bridge_ticks()
        return BridgeTicks(torch.stack(self.rows), energy, quality)


def design():
    plan = ps.checked(DESIGN, ps.committed(DESIGN))
    if (
        plan["pins"] != {name: ps.committed(ps.RESULTS / name) for name in plan["base"]}
        or plan["cohort"] != corpus.PLAN["cohort"]
        or plan["timing"]["tick_samples"] != SAMPLES
        or plan["primary"] != "wide"
        or plan["training"] != ["wide", "speech", "anchor", "random", "timing", "uniform"]
        or plan["acoustic"]["widths"] != dict.fromkeys(plan["training"], WIDTH)
        or not np.array_equal(
            np.array(
                [plan["acoustic"]["base_tolerance"], plan["acoustic"]["clock_tolerance"]],
                np.float32,
            ),
            LIMITS,
        )
    ):
        raise ValueError("Different context reply study")
    return plan


def setup():
    plan = design()
    stamp = corpus.read("inputs")
    if stamp["dependencies"] != parent.reply.dependencies() or stamp["folds"] != ps.digest(
        corpus.META
    ):
        raise ValueError("Changed prior speech inputs")
    lock = replay.committed(replay.pool.FIT)
    meta = replay.validate()
    previous = replay.committed(replay.OUT)
    if previous["inputs"] != meta or not previous["arms"]["wide"]["corpora"]["all"]["pass"]:
        raise ValueError("Unverified streaming encoder")
    views = replay.views.PLAN["views"]
    for arm in ("wide", "speech", "small"):
        if replay.views.CFG["exponents"][lock["models"][arm]["selected"]] != 0:
            raise ValueError("Different whitening across contexts")
    names = views["wide"]
    if views["speech"] != [names[0], names[0], *names[2:]] or views["small"] != [names[0]] * 5:
        raise ValueError("Inconsistent five-view counterfactuals")
    files = [
        DESIGN,
        Path("scripts/v6_context_reply_data.py"),
        replay.OUT,
        Path("scripts/v6_listener_reply_data.py"),
        Path("scripts/v6_reply_stream.py"),
        Path("scripts/v6_resolution_slots.py"),
    ]
    sources = {str(p): ps.committed(p) for p in files}
    return stamp, {"base": plan["pins"], "sources": sources, "encoder": meta, "width": WIDTH}


def build():
    return ContextSlots(replay.build("wide", replay.reader("wide")))


def aligned(got, row):
    n = int((row[:, -3] > 0).sum())
    if (
        got.shape != (1, n, WIDTH + 4)
        or got.dtype != np.float32
        or not np.isfinite(got).all()
        or n < 1
    ):
        raise ValueError("Invalid or missing context slot")
    result = np.zeros((len(row), WIDTH + 4), np.float32)
    result[:n] = got[0]
    raw = np.abs(result[:, :ANCHOR] - row[:, :ANCHOR]).max()
    clock = np.abs(result[:, -4:] - row[:, -4:]).max()
    errors = np.array([raw, clock], np.float32)
    if not np.all(errors <= LIMITS):
        raise ValueError("Anchor or clock no longer agrees with the frozen trial")
    result[:, :ANCHOR] = row[:, :ANCHOR]
    result[:, -4:] = row[:, -4:]
    return result, errors


def process_block(model, signals, rows):
    records = [
        aligned(stream.group(model, x, WIDTH).numpy(), row)
        for x, row in zip(signals, rows, strict=True)
    ]
    return {
        "small": np.stack([r for r, _ in records]),
        "errors": np.stack([e for _, e in records]).max(0),
    }


def check(data, ref):
    if set(data) != {"errors", "small"}:
        raise ValueError("Unknown context payload")
    errors = data["errors"]
    values = data["small"]
    if (
        errors.shape != (2,)
        or errors.dtype != np.float32
        or not np.all((errors >= 0) & (errors <= LIMITS))
    ):
        raise ValueError("Invalid alignment evidence")
    parent.prior.check_slots(values, ref, WIDTH)
    if not np.array_equal(values[:, :, :ANCHOR], ref[:, :, :ANCHOR]):
        raise ValueError("Mismatched frozen input")


def block(meta, split, offset):
    return ROOT / "blocks" / f"{split}.{offset}.npz", meta | {"split": split, "start": offset}


@torch.inference_mode()
def prepare(seconds):
    if LOCK.exists() or not 0 < seconds <= 7200:
        raise ValueError("Invalid time budget or inputs already frozen")
    start = time.monotonic()
    stamp, meta = setup()
    model = None
    for split, panel in corpus.panels().items():
        ref = parent.original(stamp, split)
        waves = parent.clips(split, stamp, panel)
        for offset in range(0, len(ref), BLOCK):
            target, info = block(meta, split, offset)
            rows = ref[offset : offset + BLOCK]
            found = parent.study.bank.block(target, info, True)
            if found is not None:
                check(found, rows)
                continue
            if time.monotonic() - start >= seconds:
                print("paused", split, offset, flush=True)
                return
            if model is None:
                model = build()
            data = process_block(model, waves[offset : offset + BLOCK], rows)
            check(data, rows)
            save(target, info, data)
            check(parent.study.bank.block(target, info, False), rows)
            print(
                split, offset + len(rows), len(ref), round(time.monotonic() - start, 2), flush=True
            )
    if setup()[1] != meta:
        raise ValueError("Encoder changed during extraction")
    print("complete", flush=True)


def path(split):
    if split not in corpus.PLAN["cohort"]:
        raise ValueError("Unknown split")
    return ROOT / "inputs" / f"{split}_context.npz"


def assemble(stamp, meta, split, publish):
    ref = parent.original(stamp, split)
    blocks = []
    for offset in range(0, len(ref), BLOCK):
        rows = parent.study.bank.block(*block(meta, split, offset), False)
        check(rows, ref[offset : offset + BLOCK])
        blocks.append(rows)
    values = np.concatenate([k["small"] for k in blocks])
    errors = np.stack([k["errors"] for k in blocks]).max(0)
    target = path(split)
    if publish:
        sha = parent.audio.publish(target, {"small": values})
    else:
        sha = digest(target)
        data = parent.audio.load(target, sha)
        if set(data) != {"small"} or not np.array_equal(data["small"], values):
            raise ValueError("Changed assembled context slots")
    return {
        "file": target.name,
        "shape": {"small": list(values.shape)},
        "sha": sha,
        "alignment": errors.tolist(),
    }


def seal(verify=False):
    if not verify and LOCK.exists():
        raise ValueError("Inputs already committed")
    stamp, meta = setup()
    parts = {s: assemble(stamp, meta, s, not verify) for s in corpus.PLAN["cohort"]}
    record = {"parts": parts, "metadata": meta}
    if verify:
        if ps.checked(LOCK, ps.committed(LOCK)) != record:
            raise ValueError("Changed sealed inputs")
    else:
        ps.write_json(LOCK, record)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare", "seal", "verify"])
    parser.add_argument("--seconds", type=int, default=1800)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.mode == "prepare":
        prepare(args.seconds)
    else:
        seal(args.mode == "verify")
        print(args.mode, digest(LOCK))
