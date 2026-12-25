import argparse
import json
from pathlib import Path

import numpy as np
import torch
from score_transcript import matching, reference
from train_conversation import dataset, predict

from adaptive_s2s.conversation_model import TICK, WINDOW, detections, load_conversation


def examples(root, model, split):
    rows = json.loads((root / "manifest.json").read_text())
    x, labels, spans = dataset(root, rows, split, model.frontend)
    probabilities, tokens = predict(model, x, True, "cpu")
    by_meeting = {}
    for name, s in spans.items():
        n = s.stop - s.start
        tail = n % WINDOW
        scores = probabilities[s, 1]
        if tail:
            scores[-tail:] = model.predict(tokens[s][-tail:].tolist())[:, 1]
        target = labels.flatten(0, 1).numpy()[s, 1]
        scores = np.where(target >= 0, scores, -1.0)
        proposed = [
            (round(a * TICK, 3), round(b * TICK, 3), round(float(scores[a:b].max()), 4))
            for a, b in detections(scores, model.thresholds[1])
        ]
        by_meeting[name] = (target, proposed)
    return by_meeting


def evaluate(data, cut):
    tp = pred = total = eligible = ticks = 0
    for target, proposed in data.values():
        actual = reference(target)
        selected = [(a, b) for a, b, peak in proposed if peak >= cut]
        tp += len(matching(actual, selected, "iou"))
        pred += len(selected)
        total += len(actual)
        ticks += len(target)
        eligible += int((target >= 0).sum())
    return {
        "cut": cut,
        "hits": tp,
        "predicted": pred,
        "actual": total,
        "eligible": eligible,
        "ticks": ticks,
        "precision": tp / max(pred, 1),
        "recall": tp / max(total, 1),
        "false_alarms_per_10m": (pred - tp) * 600 / (ticks * TICK),
    }


def choose(data):
    sweep = [evaluate(data, i / 1000) for i in range(800, 1001, 5)]
    valid = [r for r in sweep if r["precision"] >= 0.9 and r["false_alarms_per_10m"] <= 1.0]
    if not valid:
        raise ValueError("No validation threshold satisfies both precision and false alarm targets")
    return max(valid, key=lambda r: (r["recall"], r["precision"])), sweep


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/conversation"))
    parser.add_argument("--out", type=Path, default=Path("out/conversation"))
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    model = load_conversation(args.model or args.out / "wavlm-42/scratch.pt")
    validation = examples(args.data, model, "validation")
    selected, table = choose(validation)
    print("chosen", selected, flush=True)
    result = {"model_sha256": model.fingerprint, "development": selected, "sweep": table}
    if args.test:
        for name, root in (("AMI", args.data), ("ICSI", args.data / "icsi")):
            by_meeting = examples(root, model, "test")
            result[name] = {
                "selected": evaluate(by_meeting, selected["cut"]),
                "all": evaluate(by_meeting, 0.0),
            }
            print(name, result[name])
    (args.out / "agent-cues.json").write_text(json.dumps(result, indent=2) + "\n")
