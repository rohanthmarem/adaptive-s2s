import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

from scripts import run_v6_reversal as job
from scripts import v6_reversal_inputs as inputs
from scripts import v6_reversal_metrics as scoring
from scripts.v6_prosem import committed as pin
from scripts.v6_rav_ratings_data import committed, write_once

OUT = job.PLAN.with_name("reversal_validation.json")
HERE = Path("scripts/v6_reversal_report.py")
CHECKPOINTS = ("first", "ce", "dpo")
FILES = {"first.pt", "ce.pt", "dpo.pt", "outputs.npz"}
SHAPES = {
    f"branches.{layer}.{branch}": shape
    for layer in (22, 23)
    for branch, shape in (("a", (4, 3584)), ("b", (1024, 4)))
}


def positive(x):
    return type(x) in (float, int) and math.isfinite(x) and x > 0


def trajectories(path, timing):
    with np.load(path, allow_pickle=False) as panel:
        if sorted(panel.files) != sorted(scoring.ARMS) or timing.keys() != scoring.ARMS.keys():
            raise ValueError("Missing generation conditions")
        result = {k: panel[k] for k in scoring.ARMS}
    for arm, n in scoring.ARMS.items():
        replies = scoring.paths(result[arm], n)
        end_counts = {str(k): sum(row[-1] == k for row in replies) for k in scoring.STOP}
        repeats = 4 if n == 160 else 2
        counts = {
            "rows": n,
            "tokens": sum(map(len, replies)),
            "stops": end_counts,
            "capped": n - sum(end_counts.values()),
            "replay_rows": repeats,
            "replay_tokens": sum(map(len, replies[:repeats])),
        }
        row = timing[arm]
        if row.keys() != counts.keys() | {"elapsed_s", "first_token_s", "later_token_s"} or any(
            row[k] != v for k, v in counts.items()
        ):
            raise ValueError("Decoder drift or truncated replay")
        if not positive(row["elapsed_s"]) or not positive(row["first_token_s"]):
            raise ValueError("Invalid generation duration")
        if counts["tokens"] > n:
            if not positive(row["later_token_s"]):
                raise ValueError("Missing autoregressive timing")
        elif row["later_token_s"] is not None:
            raise ValueError("Unexpected autoregressive timing")
    return result


def updates(rows, hashes, orders, chosen, rejected):
    if set(rows) != set(CHECKPOINTS) or set(hashes) != set(rows) or len(set(hashes.values())) != 3:
        raise ValueError("Expected three independent checkpoints")
    for name in CHECKPOINTS:
        row = rows[name]
        paired = name == "dpo"
        expected = {
            "steps": 160,
            "rows": 640,
            "controls": 128,
            "pairs": 512 if paired else 0,
            "chosen_tokens": chosen,
            "rejected_tokens": rejected if paired else 0,
            "order_sha256": orders[int(name != "first")],
            "state_sha256": hashes[name],
            "reference_sha256": hashes["first"] if paired else None,
        }
        if any(row[k] != v for k, v in expected.items()) or not re.fullmatch(
            "[0-9a-f]{64}", row["start_sha256"]
        ):
            raise ValueError("Wrong training schedule or adapter state")
        if (name == "first" and row["start_sha256"] in hashes.values()) or (
            name != "first" and row["start_sha256"] != hashes["first"]
        ):
            raise ValueError("Broken checkpoint fork")
        if (
            not all(positive(row[k]) for k in ("loss", "ce", "mean_grad_norm", "peak_grad_norm"))
            or row["mean_grad_norm"] > row["peak_grad_norm"]
            or type(row["clipped_steps"]) is not int
            or not 0 <= row["clipped_steps"] <= 160
        ):
            raise ValueError("Invalid objective or gradient")
        penalty = row["dpo"]
        if (
            (paired and not positive(penalty))
            or (not paired and penalty != 0)
            or not math.isclose(
                row["loss"], row["ce"] + penalty * row["pairs"] / row["rows"], rel_tol=1e-12
            )
        ):
            raise ValueError("Inconsistent cross entropy or preference loss")


def checkpoints(root, training):
    import hashlib

    import torch

    from scripts import v6_reversal_fit as trainer

    hashes = {}
    for key in CHECKPOINTS:
        state = torch.load(root / (key + ".pt"), map_location="cpu", weights_only=True)
        if set(state) != set(SHAPES) or not all(
            type(w) is torch.Tensor
            and tuple(w.shape) == SHAPES[k]
            and w.dtype == torch.float32
            and not w.requires_grad
            and w.is_contiguous()
            and torch.isfinite(w).all()
            and w.count_nonzero()
            for k, w in state.items()
        ):
            raise ValueError("Malformed adapter")
        hashes[key] = trainer._digest(state)
    rng = torch.Generator(device="cpu").manual_seed(scoring.PLAN["fit"]["seed"])
    orders = [
        hashlib.sha256(
            torch.randperm(160, generator=rng, device="cpu")
            .numpy()
            .astype("<i8", copy=False)
            .tobytes()
        ).hexdigest()
        for _ in range(2)
    ]
    with np.load(inputs.ROOT / "train.npz", allow_pickle=False) as f:
        _, replies, preference = trainer.validate(f["prompts"], f["replies"], f["preference"])
    updates(
        training,
        hashes,
        orders,
        int((replies[:, 0] >= 0).sum()),
        int((replies[preference, 1] >= 0).sum()),
    )
    return hashes


def inspect(key):
    root = job.folder(key)
    if (
        root.is_symlink()
        or {p.name for p in root.iterdir()} != FILES | {"source.json", "complete.json"}
        or any(
            p.is_symlink() or not p.is_file() or p.stat().st_size > 2_000_000
            for p in root.iterdir()
        )
    ):
        raise ValueError("Unexpected reversal artifacts")
    source = root / "source.json"
    if json.loads(source.read_bytes()) != job.signature() or scoring.PLAN != committed(job.PLAN):
        raise ValueError("Changed model, study or input")
    complete = root / "complete.json"
    rec = json.loads(complete.read_bytes())
    expected = {
        "study": job.STUDY,
        "job": key,
        "source": job.sha(source),
        "model_sha": job.BASE,
        "transformers": scoring.PLAN["backbone"]["transformers"],
        "outputs": {name: job.sha(root / name) for name in FILES},
    }
    if (
        any(rec[k] != v for k, v in expected.items())
        or rec["unchanged"] is not True
        or rec["device"] not in ("Tesla T4", "NVIDIA T4")
        or not re.fullmatch(r"\d+\.\d+\.\d+\+cu\d+", rec["torch"])
    ):
        raise ValueError("Unverified run")
    if (
        not positive(rec["seconds"])
        or not positive(rec["fit_seconds"])
        or rec["seconds"] <= rec["fit_seconds"]
        or type(rec["peak_bytes"]) != int
        or rec["peak_bytes"] <= 0
    ):
        raise ValueError("Invalid resource accounting")
    matrices = trajectories(root / "outputs.npz", rec["timing"])
    hashes = checkpoints(root, rec["training"])
    if (
        rec["fit_seconds"] + sum(row["elapsed_s"] for row in rec["timing"].values())
        > rec["seconds"]
    ):
        raise ValueError("Inconsistent worker clock")
    return {
        "job": key,
        "study": job.STUDY,
        "scope": scoring.PLAN["scope"],
        "receipt": job.sha(complete),
        "verifier": pin(HERE),
        "rubric": pin(scoring.RUBRIC),
        "metrics": pin(Path("scripts/v6_reversal_metrics.py")),
        "simulator": pin(Path("src/inkling_duplex/reply_draft_trace.py")),
        "states": hashes,
        "record": rec,
    }, matrices


def frozen():
    proof = committed(job.PRED)
    current, matrices = inspect(proof["job"])
    if proof != current:
        raise ValueError("Prediction evidence changed")
    return matrices


def measure():
    from inkling_duplex.reply_draft_trace import simulate

    generated = frozen()
    tokenizer = inputs.tokenizer()
    result = scoring.evaluate(
        generated, lambda ids: tokenizer.decode(ids, skip_special_tokens=False)
    )
    with np.load(inputs.ROOT / "train.npz", allow_pickle=False) as f:
        trace = simulate(
            f["replies"][:, 0, :].tolist(), {k: v.tolist() for k, v in generated.items()}
        )
    return {
        "predictions": pin(job.PRED),
        "scope": scoring.PLAN["scope"],
        "metric": scoring.PLAN["evaluation"]["primary"],
        "results": result,
        "offline_draft_counts_only": json.loads(json.dumps(trace, allow_nan=False)),
        "promote": False,
    }


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze")
    mode.add_argument("--score", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        proof, _ = inspect(args.freeze)
        write_once(job.PRED, proof)
        print("Frozen", job.sha(job.PRED), proof["record"]["seconds"])
        return
    report = measure()
    if args.verify:
        if report != committed(OUT):
            raise ValueError("Reversal replay changed")
    else:
        write_once(OUT, report)
    print("Verified" if args.verify else "Scored", job.sha(OUT), report["results"]["passed"])


if __name__ == "__main__":
    main()
