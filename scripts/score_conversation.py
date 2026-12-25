import argparse
import json
from pathlib import Path

import numpy as np
import torch
from train_conversation import dataset, predict, report

from adaptive_s2s.conversation_model import LABELS, WINDOW, load_conversation
from adaptive_s2s.delivery_model import RATE

SEEDS = (42, 17, 83)


def partitions(rows):
    groups = {}
    roles = {}
    for row in rows:
        split = row["split"]
        group = groups.setdefault(split, {"meetings": [], "speakers": set(), "samples": 0})
        group["meetings"].append(row["meeting"])
        group["samples"] += row["samples"]
        people = row["speakers"]
        for speaker in people.values() if isinstance(people, dict) else people:
            if roles.setdefault(speaker, split) != split:
                raise ValueError(f"Participant overlap in {row['meeting']}")
            group["speakers"].add(speaker)
    return {
        key: {
            "meetings": g["meetings"],
            "speakers": len(g["speakers"]),
            "hours": g["samples"] / RATE / 3600,
        }
        for key, g in groups.items()
    }


@torch.inference_mode()
def score(path, data):
    discrete = path.stem != "continuous"
    model = load_conversation(path, allow_continuous=not discrete)
    x, _, spans = data
    scores, ids = predict(model, x, discrete, "cpu")
    for s in spans.values():
        remainder = (s.stop - s.start) % WINDOW
        if remainder:
            tail = slice(s.stop - remainder, s.stop)
            if discrete:
                scores[tail] = model.predict(ids[tail].tolist())
            else:
                features = x[tail.start // WINDOW, :remainder][None].float()
                scores[tail] = (
                    model.logits(model.codec.encode(features, discrete=False)).sigmoid()[0].numpy()
                )
    result = report(data, scores, model.thresholds)
    result["macro_ap"] = float(np.mean([result[k]["ap"] for k in LABELS]))
    result["sha256"] = model.fingerprint
    if discrete:
        _, counts = np.unique(np.concatenate([ids[s] for s in spans.values()]), return_counts=True)
        p = counts / counts.sum()
        result["unique_ids"] = len(counts)
        result["entropy_bits"] = float(-p @ np.log2(p))
    return result


def configurations(frontend):
    for seed in SEEDS:
        if frontend == "wavlm":
            variants = ("scratch", "continuous")
        else:
            variants = (
                ("adapted", "frozen", "continuous", "scratch") if seed == 42 else ("adapted", "frozen")
            )
        for variant in variants:
            base = Path() if frontend == "acoustic" and seed == 42 else Path(f"{frontend}-{seed}")
            yield f"{frontend}-{variant}", seed, base / f"{variant}.pt"


def evaluate(args):
    torch.set_num_threads(3)
    directory = args.data / "icsi" if args.icsi else args.data
    rows = json.loads((directory / "manifest.json").read_text())
    results = {"partitions": partitions(rows), "runs": {}}
    print(results["partitions"], flush=True)
    for frontend in ("wavlm",) if args.icsi else ("acoustic", "wavlm"):
        data = dataset(directory, rows, "test", frontend)
        for name, seed, path in configurations(frontend):
            metrics = score(args.out / path, data)
            print(
                name,
                seed,
                "macro AP",
                round(metrics["macro_ap"], 4),
                {
                    k: [
                        round(metrics[k][v], 3)
                        for v in ("ap", "precision", "recall", "false_alarms_per_10m")
                    ]
                    for k in LABELS
                },
                flush=True,
            )
            results["runs"].setdefault(name, {})[seed] = metrics
        del data
    results["mean_ap"] = {
        name: float(np.mean([m["macro_ap"] for m in group.values()]))
        for name, group in results["runs"].items()
    }
    file = "icsi-metrics.json" if args.icsi else "metrics.json"
    (args.out / file).write_text(json.dumps(results, indent=2) + "\n")
    print(results["mean_ap"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/conversation"))
    parser.add_argument("--out", type=Path, default=Path("out/conversation"))
    parser.add_argument("--icsi", action="store_true")
    evaluate(parser.parse_args())
