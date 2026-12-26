import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from adaptive_s2s.map_bridge import ChunkDecision, exchange
from scripts.maptask_download import WORK, checksum
from scripts.maptask_eval import TASKS, load_records, match
from scripts.v6_map_chunks import PLAN, SOURCE, chunks, read

OUTPUT = WORK / "decisions"


class Ragged:
    def __init__(self, values, length):
        if (
            values.ndim != 2
            or length.ndim != 1
            or np.any(length < 1)
            or len(values) != length.sum()
        ):
            raise ValueError("Invalid packed audio")
        self.length = torch.as_tensor(length, dtype=torch.long)
        self.data = torch.as_tensor(values, dtype=torch.float32)
        self.offsets = self.length.cumsum(0) - self.length

    def batch(self, selected):
        length = self.length[selected]
        step = torch.arange(int(length.max()))[None]
        valid = step < length[:, None]
        indices = self.offsets[selected, None] + step
        return self.data[indices.masked_fill(~valid, 0)].masked_fill(
            ~valid[..., None], 0
        ), valid


def examples(rows, task, shuffled, seed):
    eligible = torch.tensor([i for i, row in enumerate(rows) if row[task] is not None])
    records = [rows[i] for i in eligible.tolist()]
    labels = np.array([r[task] for r in records])
    if set(labels) != {0, 1}:
        raise ValueError("Both labels required")
    if shuffled:
        labels = np.random.default_rng(seed).permutation(labels)
        records = [
            {**row, task: int(y)} for row, y in zip(records, labels, strict=True)
        ]
    lookup = {row["id"]: i for i, row in enumerate(records)}
    pairs = [(lookup[a], lookup[b]) for a, b in match(records, task=task)]
    return (
        eligible,
        torch.tensor(labels, dtype=torch.float32),
        torch.tensor(pairs, dtype=torch.long).reshape(-1, 2),
    )


def fit(turns, rows, task, shuffled, seed, options):
    torch.manual_seed(seed)
    available, labels, pairs = examples(rows, task, shuffled, seed)
    model = ChunkDecision(turns.data.size(1), options["dim"], options["dropout"])
    train = torch.zeros(len(rows), dtype=torch.bool)
    train[available] = True
    model.calibrate(turns.data, torch.repeat_interleave(train, turns.length))
    weights = len(labels) / (2 * labels.long().bincount()[labels.long()])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=options["lr"], weight_decay=options["weight_decay"]
    )
    for _ in range(options["epochs"]):
        batches = torch.randperm(len(available)).split(options["batch"])
        pair_order = torch.randperm(len(pairs)).tensor_split(len(batches))
        for sample, pair_ix in zip(batches, pair_order, strict=True):
            selected = torch.cat([sample, pairs[pair_ix].flatten()])
            logits = model(*turns.batch(available[selected]))
            loss = F.binary_cross_entropy_with_logits(
                logits[: len(sample)], labels[sample], weight=weights[sample]
            )
            if len(pair_ix):
                left, right = logits[len(sample) :].reshape(-1, 2).unbind(1)
                loss = loss + options["pair_weight"] * F.softplus(right - left).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
    return model.eval()


@torch.inference_mode()
def predict(model, turns):
    blocks = torch.arange(len(turns.length)).split(128)
    values = torch.cat([model(*turns.batch(ix)) for ix in blocks])
    if not torch.isfinite(values).all():
        raise ValueError("Nonfinite scores")
    return values.numpy()


def data(part, arm, rows):
    return Ragged(*read(part, arm, [r["id"] for r in rows]))


def identity(task, arm):
    return {
        "task": task,
        "arm": arm,
        "protocol": checksum(SOURCE),
        "code": checksum(Path(__file__)),
        "training_labels": checksum(WORK / "train" / "labels.jsonl"),
        "training_chunks": checksum(chunks("train", arm)),
    }


def models(task, arm):
    options = PLAN["supervised"]
    head = OUTPUT / "fit" / task / (arm + ".pt")
    stamp = identity(task, arm)
    if not head.exists():
        rows = load_records("train")
        turns = data("train", arm, rows)
        heads = [
            fit(turns, rows, task, arm == "alpha157_random", seed, options)
            for seed in options["seed"]
        ]
        head.parent.mkdir(parents=True, exist_ok=True)
        tmp = head.with_suffix(".tmp")
        torch.save(
            {
                "identity": stamp,
                "width": turns.data.size(1),
                "weights": [h.state_dict() for h in heads],
            },
            tmp,
        )
        tmp.replace(head)
    result = torch.load(head, weights_only=True, map_location="cpu")
    if result["identity"] != stamp or len(result["weights"]) != len(options["seed"]):
        raise ValueError("Use a new directory for a changed training recipe")
    ensemble = []
    for state in result["weights"]:
        model = ChunkDecision(result["width"], options["dim"], options["dropout"])
        model.load_state_dict(state)
        ensemble.append(model.eval())
    return ensemble, checksum(head)


def run(part, task, arm):
    trained = "alpha157" if arm in ("alpha157_reversed", "alpha157_exchanged") else arm
    if part == "test":
        validation = OUTPUT / "dev" / task / (arm + ".json")
        path = OUTPUT / "fit" / task / (trained + ".pt")
        if not path.is_file() or not validation.is_file():
            raise ValueError("Freeze validation scores before inference")
        if checksum(path) != json.loads(validation.read_bytes())["head"]:
            raise ValueError("Model changed after validation")
    ensemble, head = models(task, trained)
    rows = load_records(part, labels=False)
    turns = data(part, arm, rows)
    scores = np.stack([predict(model, turns) for model in ensemble])
    if arm == "alpha157_exchanged":
        scores = scores[:, exchange(rows, 17)]
    result = {
        "head": head,
        "model": trained,
        "arm": arm,
        "task": task,
        "part": part,
        "training": identity(task, trained),
        "chunks": checksum(chunks(part, arm)),
        "scores": dict(
            zip([r["id"] for r in rows], scores.mean(0).tolist(), strict=True)
        ),
    }
    output = OUTPUT / part / task / (arm + ".json")
    content = json.dumps(result, allow_nan=False, sort_keys=True)
    if output.is_file() and output.read_text() != content:
        raise ValueError("Refusing to overwrite different predictions")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(content)
    print(part, task, arm, scores.shape, checksum(output), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["dev", "test"], required=True)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument(
        "--arms", nargs="+", choices=PLAN["arms"], default=list(PLAN["arms"])
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    for task in args.tasks:
        for arm in args.arms:
            run(args.part, task, arm)
