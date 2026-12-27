import argparse
import copy
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch.nn import functional as F

from adaptive_s2s.continuous_events import CueHead
from scripts.v6_cache import digest
from scripts.v6_continuous_data import (
    MODELS,
    PLAN,
    PLAN_PATH,
    ROOT,
    Baseline,
    load_signal,
    sessions,
    verify,
)
from scripts.v6_continuous_metrics import tune

TRAIN = PLAN["training"]
LAG = PLAN["representation"]["lag"]
CUES = PLAN["data"]["events"]
HEADS = ROOT / "heads"
ARMS = [f"{name}_{head}" for name in MODELS for head in TRAIN["heads"]] + ["v5_native"]


@dataclass
class Track:
    recording: str
    team: str
    hidden: np.ndarray
    target: np.ndarray


def tracks(split, name):
    result = []
    for row in sessions(split):
        path = Path(row["folder"]) / "events" / (row["meeting"] + ".npy")
        values = np.load(path)
        if (
            values.shape != (row["ticks"], 2)
            or not np.isin(values, [-1, 0, 1]).all()
            or len(values) <= LAG
        ):
            raise ValueError(f"Unexpected annotations in {path}")
        result.append(
            Track(row["meeting"], row["team"], load_signal(row, name), values)
        )
    return result


def fingerprint(records):
    h = hashlib.sha256()
    for row in records:
        h.update(
            json.dumps(
                [row.recording, row.team, row.hidden.shape, row.target.shape]
            ).encode()
        )
        h.update(row.hidden)
        h.update(row.target)
    return h.hexdigest()


def normalize(head, records):
    moments = np.zeros((2, len(head.center)), dtype=np.float64)
    n = 0
    for track in records:
        for start in range(0, len(track.hidden), 4096):
            part = track.hidden[start : start + 4096].astype(np.float64)
            moments[0] += part.sum(0)
            moments[1] += np.einsum("ij,ij->j", part, part)
            n += len(part)
    center = moments[0] / n
    scale = np.maximum(moments[1] / n - center**2, 1e-8) ** 0.5
    head.center.copy_(torch.from_numpy(center))
    head.scale.copy_(torch.from_numpy(scale))


def batches(records, rng, batch_size=TRAIN["batch"]):
    size, prior = TRAIN["steps"], TRAIN["replay"]
    blocks = [(r, start) for r in records for start in range(0, len(r.hidden), size)]
    rng.shuffle(blocks)
    for first in range(0, len(blocks), batch_size):
        block = blocks[first : first + batch_size]
        shape = (len(block), size + prior)
        x = np.zeros((*shape, records[0].hidden.shape[1]), dtype=np.float16)
        y = np.full((*shape, 2), -1, dtype=np.float32)
        valid = np.zeros(shape, dtype=bool)
        for i, (r, start) in enumerate(block):
            a = max(0, start - prior)
            b = min(start + size, len(r.hidden))
            shift = prior - start
            x[i, a + shift : b + shift] = r.hidden[a:b]
            valid[i, a + shift : b + shift] = True
            first_labeled = max(start, LAG)
            y[i, first_labeled + shift : b + shift] = r.target[
                first_labeled - LAG : b - LAG
            ]
        yield torch.from_numpy(x).float(), torch.from_numpy(y), torch.from_numpy(valid)


def team_ap(scored):
    groups = {}
    for team, labels, scores in scored:
        groups.setdefault(team, []).append((labels, scores))
    result = {}
    for team, records in sorted(groups.items()):
        truth, scores = (np.vstack(data) for data in zip(*records, strict=True))
        if scores.shape != truth.shape or not np.isfinite(scores).all():
            raise ValueError("Invalid cue predictions")
        result[team] = []
        for target, probs in zip(truth.T, scores.T, strict=True):
            valid = target >= 0
            if len(np.unique(target[valid])) < 2:
                raise ValueError(f"Missing class in team {team}")
            result[team].append(
                float(average_precision_score(target[valid], probs[valid]))
            )
    return result


def validation_score(table):
    return float(np.mean(list(table.values())))


@torch.inference_mode()
def probabilities(head, x):
    return head(torch.from_numpy(x)[None].float())[0].sigmoid().numpy()


def evaluate(head, records, lag=LAG):
    if not 0 <= lag <= LAG:
        raise ValueError("Unexpected event delay")
    values = []
    for track in records:
        p = probabilities(head, track.hidden)
        n = len(p) - LAG
        values.append((track.team, track.target[:n], p[lag : n + lag]))
    return values


def calibrate(scored):
    return [
        tune(
            [(y[:, i], p[:, i]) for _, y, p in scored],
            PLAN["selection"]["thresholds"],
            PLAN["event"]["collar_ticks"],
        )
        for i in range(len(CUES))
    ]


def fit(name, training, validation, epochs=TRAIN["epochs"]):
    torch.manual_seed(TRAIN["seed"])
    rng = np.random.default_rng(TRAIN["seed"])
    net = CueHead(training[0].hidden.shape[1], name, TRAIN["channels"])
    normalize(net, training)
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=TRAIN["lr"], weight_decay=TRAIN["decay"]
    )
    positive = torch.full((2,), float(TRAIN["positive_weight"]))
    best = None
    scores = []
    start = time.monotonic()
    for epoch in range(epochs):
        net.train()
        for x, y, valid in batches(training, rng):
            optimizer.zero_grad(set_to_none=True)
            logits = net(x, valid)
            loss = F.binary_cross_entropy_with_logits(
                logits, y.clamp_min(0), pos_weight=positive, reduction="none"
            )
            mask = y >= 0
            if not mask.any():
                continue
            cost = (loss * mask).sum() / mask.sum()
            if not torch.isfinite(cost):
                raise ValueError("Non-finite event loss")
            cost.backward()
            optimizer.step()
        table = team_ap(evaluate(net.eval(), validation))
        score = validation_score(table)
        print(
            name,
            epoch + 1,
            round(score, 6),
            round(time.monotonic() - start, 2),
            flush=True,
        )
        if best is None or score > max(scores):
            best = copy.deepcopy(net)
        scores.append(score)
    scored = evaluate(best, validation)
    return best, {
        "scores": scores,
        "selected_epoch": int(np.argmax(scores)) + 1,
        "by_team": team_ap(scored),
        "thresholds": calibrate(scored),
    }


def train(arm):
    verify()
    name, kind = arm.split("_")
    dev = tracks("validation", name)
    run = {
        "arm": arm,
        "model": MODELS[name]["sha"],
        "plan": digest(PLAN_PATH),
        "dev": fingerprint(dev),
        "script": digest(Path(__file__)),
        "selection": digest(Path(__file__).with_name("v6_continuous_metrics.py")),
    }
    if kind == "native":
        net = Baseline().model.event_head
        scored = evaluate(net, dev, lag=0)
        record = {"by_team": team_ap(scored), "thresholds": calibrate(scored)}
    else:
        training = tracks("train", name)
        if {t.team for t in training} & {t.team for t in dev}:
            raise ValueError("Development team seen during training")
        run["train"] = fingerprint(training)
        net, record = fit(kind, training, dev)
    HEADS.mkdir(parents=True, exist_ok=True)
    pt = HEADS / f"{arm}.pt"
    tmp = pt.with_suffix(".tmp")
    torch.save(
        {
            "meta": run,
            "config": {"width": dev[0].hidden.shape[1], "name": kind},
            "state": net.state_dict(),
        },
        tmp,
    )
    tmp.replace(pt)
    record.update(run, lag=0 if kind == "native" else LAG, sha=digest(pt))
    tmp.write_text(json.dumps(record, allow_nan=False, indent=2) + "\n")
    tmp.replace(pt.with_suffix(".json"))
    print(arm, validation_score(record["by_team"]), record["thresholds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=ARMS)
    torch.set_num_threads(1)
    train(parser.parse_args().arm)
