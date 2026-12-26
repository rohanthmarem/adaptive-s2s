import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from v6_alignment_data import (
    ALPHABET,
    PROTOCOL,
    SPEC,
    SR,
    WORK,
    fingerprint,
    load_clips,
    save,
    sha,
)

from adaptive_s2s.tick_alignment import SYMBOLS, TickAlignment, context, intervals
from adaptive_s2s.word_focus import encoder_digest

GRID = PROTOCOL["selection"]


def reshape_labels(chars, ticks):
    if not -1 <= len(chars) - 4 * ticks <= 3 or np.any(chars >= len(SYMBOLS)) or np.any(chars < 0):
        raise ValueError("Frame target and encoder do not refer to the same waveform")
    array = np.full(4 * ticks, -1, np.int64)
    array[:len(chars)] = chars[:len(array)]
    return array.reshape(ticks, 4)


def training_rows(rows, arm):
    if arm not in GRID["splits"]:
        raise ValueError("Unknown alignment recipe")
    return [r for r in rows if r["split"] == "train" and arm in ("joint", r["kind"])]


def proportional(row, by_letter):
    weights = [len(w) if by_letter else 1 for w in row["words"]]
    ends = np.cumsum([0, *weights]) * (row["samples"] / SR / sum(weights))
    return np.column_stack((ends[:-1], ends[1:]))


def measure(rows, decisions):
    failures = 0
    groups = defaultdict(list)
    for row, predicted in zip(rows, decisions, strict=True):
        if predicted is None:
            failures += 1
            error = np.full((len(row["words"]), 2), row["samples"] / SR)
        else:
            if len(row["reference"]) != len(predicted) or len(predicted) != len(row["words"]):
                raise ValueError("Every reference must be counted")
            pred = np.asarray(predicted)
            if (pred.shape != (len(row["reference"]), 2) or not np.isfinite(pred).all()
                    or np.any(pred[:, 0] >= pred[:, 1]) or pred.min() < 0 or pred.max() > row["samples"] / SR + 1e-6
                    or np.any(pred[1:, 0] < pred[:-1, 1])):
                raise ValueError("Invalid decoded word boundaries")
            error = np.abs(np.asarray(row["reference"]) - pred)
        groups[row["team"]].append(error * 1000)
    all_errors = {k: np.vstack(v) for k, v in groups.items()}
    pooled = np.vstack(list(all_errors.values()))
    return {"utterances": len(rows), "words": len(pooled), "failed": failures, "mean_ms": float(pooled.mean()),
            "median_ms": float(np.median(pooled)), "p90_ms": float(np.percentile(pooled, 90)),
            "within80": float((pooled <= 80).mean()), "teams_ms": {k: float(v.mean()) for k, v in all_errors.items()}}


class Arrays:
    def __init__(self, name, expected, rows):
        self.folder = WORK / name
        header = json.loads((self.folder / "source.json").read_text())
        receipt = json.loads((self.folder / "done.json").read_text())
        self.files = receipt["files"]
        if (any(header.get(k) != v for k, v in expected.items()) or receipt["source"] != fingerprint(header)
                or header["selection"] != sha(WORK / "clips.json") or {r["id"] for r in rows} != set(self.files)):
            raise ValueError("Incomplete or stale alignment features")

    def __call__(self, row):
        key = row["id"]
        path = self.folder / (key + ".npy")
        if sha(path) != self.files[key]:
            raise ValueError("Alignment features have changed")
        return np.load(path, allow_pickle=False)


def materialize(rows, hidden, targets):
    lengths = [r["samples"] // 1280 for r in rows]
    prefix = np.cumsum([0, *lengths])
    x = np.empty((prefix[-1], hidden(rows[0]).shape[-1]), np.float16)
    y = np.empty((prefix[-1], 4), np.int64)
    index = np.empty((prefix[-1], 3), np.int64)
    for row, lo, hi in zip(rows, prefix[:-1], prefix[1:], strict=True):
        value = hidden(row)
        if value.shape != x[lo:hi].shape or not np.isfinite(value).all():
            raise ValueError("Invalid hidden window")
        x[lo:hi] = value
        y[lo:hi] = reshape_labels(targets(row), len(value))
        index[lo:hi] = lo + context(len(value))
    return x, y, index


def estimate(net, center, scale, penalty):
    a, _, _, b = net
    w1, b1, w2, b2 = (p.detach().cpu().numpy() for p in (a.weight, a.bias, b.weight, b.bias))
    first = w1.T / np.tile(scale, 3)[:, None]
    return TickAlignment(first.astype(np.float16), b1 - np.tile(center, 3) @ first,
                         w2.T.astype(np.float16), b2, penalty)


def train(name, rows, hidden, targets, validation, path, graph):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(PROTOCOL["seed"])
    x, y, indices = materialize(rows, hidden, targets)
    center = x.mean(0, dtype=np.float32)
    scale = x.std(0, dtype=np.float32).clip(.05)
    states, targets, order = map(torch.from_numpy, (x, y, indices))
    mean, std = torch.from_numpy(center), torch.from_numpy(scale)
    net = nn.Sequential(nn.Linear(3 * x.shape[1], GRID["width"]), nn.ReLU(), nn.Dropout(GRID["dropout"]),
                        nn.Linear(GRID["width"], 4 * len(SYMBOLS)))
    opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, GRID["epochs"], eta_min=.0002)
    candidates, best = [], None
    for epoch in range(1, GRID["epochs"] + 1):
        for batch in torch.randperm(len(x)).split(768):
            inputs = (states[order[batch]].float() - mean) / std
            scores = net(inputs.flatten(1)).reshape(-1, len(SYMBOLS))
            loss = nn.functional.cross_entropy(scores, targets[batch].flatten(), ignore_index=-1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        schedule.step()
        if epoch not in GRID["epoch_choices"]:
            continue
        for penalty in GRID["blank_penalties"]:
            head = estimate(net, center, scale, penalty)
            aligned = [head.align(h, r["words"], r["samples"] / SR) for r, h in validation]
            result = measure([r for r, _ in validation], aligned)
            result.update(epoch=epoch, blank_penalty=penalty, training=name)
            candidates.append(result)
            if best is None or result["mean_ms"] < best["mean_ms"]:
                head.save(path, graph)
                best = result
        print(name, epoch, round(best["mean_ms"], 3), flush=True)
    return {"ticks": len(x), "training_clips": len(rows), "candidates": candidates, "best": best, "sha": sha(path)}


def run(encoder, output):
    root = WORK / ("fit_" + encoder.name)
    root.mkdir(exist_ok=True, parents=True)
    rows = load_clips()
    if SYMBOLS != ALPHABET or len({r["pcm"] for r in rows}) != len(rows):
        raise ValueError("Invalid phonetic alphabet or repeated recordings")
    graph = encoder_digest(encoder)
    hidden = Arrays(encoder.name, {"graph": graph}, rows)
    teacher = json.loads(SPEC.with_name("stress_protocol.json").read_text())["ctc"]
    targets = Arrays("targets", {"alphabet": SYMBOLS, "teacher": teacher}, training_rows(rows, "joint"))
    validation = [(r, hidden(r)) for r in rows if r["split"] == "validation"]
    identity = {"source": sha(SPEC), "selection": sha(WORK / "clips.json"), "graph": graph,
                "data": sha(Path(__file__).with_name("v6_alignment_data.py")), "fit": sha(Path(__file__)),
                "runtime": sha(Path("src/adaptive_s2s/tick_alignment.py")),
                "targets": sha(WORK / "targets/done.json"), "hidden": sha(WORK / encoder.name / "done.json")}
    results = {}
    for key in GRID["splits"]:
        path = root / f"{key}.npz"
        status = path.with_suffix(".json")
        saved = json.loads(status.read_text()) if status.is_file() else {}
        if (saved.get("identity") != identity or not path.is_file() or saved["result"]["sha"] != sha(path)):
            result = train(key, training_rows(rows, key), hidden, targets, validation, path, graph)
            save(status, {"identity": identity, "result": result})
        results[key] = json.loads(status.read_text())["result"]
    winner = min(results, key=lambda k: results[k]["best"]["mean_ms"])
    selected = root / (winner + ".npz")
    head = TickAlignment.load(selected, graph)
    timings, preds = [], []
    for row, h in validation:
        start = time.perf_counter_ns()
        preds.append(head.align(h, row["words"], row["samples"] / SR))
        timings.append((time.perf_counter_ns() - start) * 1e-6)
    dev = [r for r, _ in validation]
    if measure(dev, preds) != {k: v for k, v in results[winner]["best"].items()
                               if k not in {"training", "epoch", "blank_penalty"}}:
        raise ValueError("Export changed the development score")
    baseline = [intervals(np.zeros((len(h) * 4, len(SYMBOLS))), r["words"], r["samples"] / SR)
                for r, h in validation]
    report = {"identity": identity, "systems": results, "selected": winner, "bytes": selected.stat().st_size,
              "uniform_emission": measure(dev, baseline), "incremental_ms": np.percentile(timings, [50, 95]).tolist(),
              "letter_proportional": measure(dev, [proportional(r, True) for r in dev]),
              "equal_words": measure(dev, [proportional(r, False) for r in dev])}
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(winner, report["bytes"], report["incremental_ms"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", type=Path, default=WORK.parent / "alpha157")
    parser.add_argument("--out", type=Path, default=WORK / "validation.json")
    args = parser.parse_args()
    run(args.encoder, args.out)
