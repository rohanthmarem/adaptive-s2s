import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from inkling_duplex.acoustic_generation import sequence_log_probabilities
from inkling_duplex.apple_scoring import score_answers
from inkling_duplex.timed_bridge import TimedBridge
from scripts import v6_reply as reply
from scripts import v6_reply_report as report
from scripts.local_gpu import acquire_gpu
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once

ROOT = reply.corpus.ROOT / "parity"
PAD = report.PAD
ARMS = ("paired", "fixed", "continued", "wide", "timing", "text")
PAIRS = (0, 29)
FILES = [
    Path(__file__),
    Path("src/inkling_duplex/apple_scoring.py"),
    Path("src/inkling_duplex/apple_generation.py"),
    Path("src/inkling_duplex/acoustic_generation.py"),
]


def cases():
    stamp, studies = report.verified_locks()
    banks = stamp["inputs"]["val"]["data"]

    def load(name):
        bank = banks[name]
        raw = report.audio.load(reply.corpus.ROOT / "inputs" / bank["file"], bank["sha"])
        return {key: torch.from_numpy(x) for key, x in raw.items()}

    data = load("language")
    for arm in ARMS:
        bridge = None
        if arm != "text":
            study = next(study for study, arms in reply.PLAN["studies"].items() if arm in arms)
            adapter = reply.bridge_path(study, arm, studies[study])
            bridge = TimedBridge.restore(torch.load(adapter, weights_only=True, map_location="cpu"))
            name, mode = reply.PLAN["arms"][arm]
            values = load(name)[name]
            if mode == "timing":
                values[:, :, :-4] = 0
        for pair in PAIRS:
            i, j = data["pairs"][pair].tolist()
            answers = data["target"][[i, j]].long()
            for index in (i, j):
                kind = "fixed_audio" if arm == "fixed" else "text" if arm == "text" else "audio"
                ids = data[kind][index].long()
                prompt = ids[ids != PAD].unsqueeze(0)
                slots = None
                if bridge is not None:
                    chunks = values[index]
                    slots = chunks[chunks[:, -3] > 0].unsqueeze(0)
                yield f"{arm}.{pair}.{index}", prompt, answers, bridge, slots


@torch.inference_mode()
def measure(model, backend, row):
    key, prompt, answers, bridge, slots = row
    begin = perf_counter()
    if backend == "mlx":
        scores = score_answers(model, prompt, answers, PAD, bridge, slots)
    else:
        inputs = slots.expand(len(answers), -1, -1) if slots is not None else None
        scores = (
            sequence_log_probabilities(
                model, prompt.expand(len(answers), -1), answers, PAD, bridge, inputs, chunk=32
            )
            .cpu()
            .numpy()
        )
    return {"case": key, "seconds": perf_counter() - begin, "scores": scores.tolist()}


def capture(backend):
    torch.set_num_threads(1)
    items = list(cases())
    model = reply.load_decoder(backend)
    measure(model, backend, items[0])
    rows = [measure(model, backend, row) for row in items]
    ROOT.mkdir(exist_ok=True, parents=True)
    write_once(ROOT / (backend + ".json"), {"source": [digest(k) for k in FILES], "rows": rows})
    print(backend, len(rows), sum(x["seconds"] for x in rows))


def check():
    rows = []
    for backend in ("torch", "mlx"):
        record = json.loads((ROOT / (backend + ".json")).read_bytes())
        if record["source"] != [digest(k) for k in FILES]:
            raise ValueError("Code changed")
        rows.append(record["rows"])
    keys = [k[0] for k in cases()]
    if len(set(keys)) != len(keys) or any([x["case"] for x in s] != keys for s in rows):
        raise ValueError("Coverage mismatch")
    scores = np.array([[x["scores"] for x in s] for s in rows])
    error = np.abs(scores[0] - scores[1])
    gap = np.abs(np.diff(scores[0], axis=1)).ravel()
    changed = scores[0].argmax(1) != scores[1].argmax(1)
    stable = gap > 0.02
    if (
        not np.isfinite(scores).all()
        or not stable.any()
        or error.max() > 0.01
        or changed[stable].any()
    ):
        raise ValueError(f"Reference score mismatch {error.max()} {int(changed[stable].sum())}")
    result = {
        "cases": len(keys),
        "targets": int(error.size),
        "max": float(error.max()),
        "median": float(np.median(error)),
        "changed": int(changed.sum()),
        "stable": int(stable.sum()),
        "stable_changed": int(changed[stable].sum()),
        "source": [digest(k) for k in FILES],
        "arms": list(ARMS),
        "dev_indices": list(PAIRS),
        "trial_hash": [digest(ROOT / (k + ".json")) for k in ("torch", "mlx")],
        "tolerance_nats_per_token": 0.01,
        "stable_margin": 0.02,
        "timing_claim": False,
    }
    write_once(reply.corpus.DESIGN.with_name("apple_scores.json"), result)
    print({k: v for k, v in result.items() if not isinstance(v, list)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=["mlx", "torch", "check"])
    args = parser.parse_args()
    if args.backend == "check":
        check()
    else:
        with acquire_gpu("v6 paired reference checks") if args.backend == "mlx" else nullcontext():
            capture(args.backend)
