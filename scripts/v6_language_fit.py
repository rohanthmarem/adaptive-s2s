import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from scripts import v6_language_data as data
from scripts import v6_language_features as features
from scripts.v6_cache import cached, digest, save

RECIPE = data.SPEC["readout"]
PROTOCOL = data.SPEC["folds"]
MODES = ["speaker", "clip", "transfer"]


class FrameSet:
    def __init__(self, states, lengths):
        if (
            lengths.ndim != 1
            or min(lengths) < 1
            or sum(lengths.tolist()) != len(states)
        ):
            raise ValueError("Frame counts do not match the utterances")
        self.segments = states.float().split(lengths.tolist())
        self.lengths = lengths
        self.width = states.shape[-1]

    def batch(self, ids):
        return torch.cat([self.segments[i] for i in ids.tolist()]), self.lengths[ids]


class Head(nn.Module):
    def __init__(self, width, classes):
        super().__init__()
        self.up = nn.Linear(width, RECIPE["hidden"])
        self.out = nn.Linear(RECIPE["hidden"], classes)

    def forward(self, x, lengths):
        h = self.up(x).relu()
        return self.out(torch.segment_reduce(h, "mean", lengths=lengths))


def train(x, y, indices, classes, generator, target=None):
    fit, valid, test = (torch.as_tensor(vals) for vals in indices)
    model = Head(x.width, classes)
    optim = torch.optim.RMSprop(
        model.parameters(), lr=RECIPE["lr"], momentum=RECIPE["momentum"]
    )
    schedule = torch.optim.lr_scheduler.CyclicLR(
        optim,
        base_lr=RECIPE["lr"],
        max_lr=RECIPE["max_lr"],
        step_size_up=RECIPE["cyclic_step_up_epochs"],
    )
    best = None
    xv = x.batch(valid)
    for epoch in range(1, RECIPE["epochs"] + 1):
        model.train()
        order = fit[torch.randperm(len(fit), generator=generator)]
        for batch in order.split(RECIPE["batch"]):
            optim.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(*x.batch(batch)), y[batch])
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training objective")
            loss.backward()
            optim.step()
        schedule.step()
        model.eval()
        with torch.inference_mode():
            logits = model(*xv)
            if not logits.isfinite().all():
                raise ValueError("Non-finite validation outputs")
            correct = int((logits.argmax(1) == y[valid]).sum())
            if best is None or correct > best[0]:
                best = correct, epoch, copy.deepcopy(model.state_dict())
    model.load_state_dict(best[2])
    bank, ids = (x, test) if target is None else target
    with torch.inference_mode():
        probs = torch.cat(
            [model(*bank.batch(i)).softmax(1) for i in ids.split(RECIPE["batch"])]
        )
    if not probs.isfinite().all():
        raise ValueError("Non-finite test outputs")
    return best[1], best[0], probs


def load_frames(path):
    with np.load(path) as saved:
        return FrameSet(
            torch.from_numpy(saved["states"]), torch.from_numpy(saved["lengths"])
        )


def paired_target(name):
    return "urdu" if name == "emodb" else "emodb"


def prepare(name, arm, mode):
    rows = data.read(name)
    speakers = np.array([s for p, s, y in rows])
    labels = torch.tensor([y for p, s, y in rows])
    source = features.verify(name, arm)
    meta = {
        "script": digest(Path(__file__)),
        "plan": digest(data.PLAN),
        "torch": str(torch.__version__),
        "arm": arm,
        "corpus": name,
        "stage": mode,
        "features": digest(source),
        "order": data.identity(rows),
    }
    pair = None
    classes = len(data.SPEC["archives"][name]["per_class"])
    keep = np.arange(len(rows))
    if mode == "transfer":
        classes = data.SPEC["transfer"]["classes"]
        keep = np.flatnonzero(labels.numpy() < classes)
        other = paired_target(name)
        target = features.verify(other, arm)
        targets = data.read(other)
        ids = torch.tensor([i for i, (_, _, y) in enumerate(targets) if y < classes])
        meta.update(target=digest(target), target_order=data.identity(targets))
        pair = (target, ids)
    return source, pair, speakers, labels, keep, classes, meta


def outputs(name, arm, mode, seed):
    return data.ROOT / name / "probe" / arm / f"{mode}-{seed}.npz"


def run(name, arm, mode, seeds, seconds):
    start = time.monotonic()
    source, pair, speakers, labels, keep, classes, meta = prepare(name, arm, mode)
    x = None
    target = None
    for seed in seeds:
        path = outputs(name, arm, mode, seed)
        stamp = meta | {"seed": seed}
        if cached(path, stamp):
            continue
        if time.monotonic() - start > seconds:
            return
        if x is None:
            x = load_frames(source)
            if pair:
                target = load_frames(pair[0]), pair[1]
        torch.manual_seed(RECIPE["init"])
        generator = torch.Generator().manual_seed(RECIPE["init"])
        held_ids = []
        reports = []
        probs = []
        cuts = data.folds(speakers[keep], seed, "speaker" if pair else mode)
        for index, split in enumerate(cuts):
            if time.monotonic() - start > seconds:
                return
            indices = [keep[i] for i in split]
            epoch, correct, pred = train(x, labels, indices, classes, generator, target)
            reports.append([epoch, correct, len(indices[1]), len(indices[2])])
            held_ids.extend(indices[-1])
            probs.append(pred.numpy())
            print(
                name,
                arm,
                mode,
                seed,
                index,
                round(time.monotonic() - start, 2),
                flush=True,
            )
        if not np.array_equal(sorted(held_ids), keep):
            raise ValueError("Incomplete evaluation")
        save(
            path,
            stamp,
            {
                "held": np.asarray(held_ids),
                "fit": np.array(reports),
                "probs": np.stack(probs) if pair else np.concatenate(probs),
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=list(data.SPEC["archives"]))
    parser.add_argument("arm", choices=features.ARMS)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--seed", type=int, choices=PROTOCOL["seeds"])
    parser.add_argument("--seconds", type=float, default=float("inf"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(
        args.name,
        args.arm,
        args.mode,
        [args.seed] if args.seed else PROTOCOL["seeds"],
        args.seconds,
    )
