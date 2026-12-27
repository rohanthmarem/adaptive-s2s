import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from adaptive_s2s.continuous_events import CueHead
from scripts import v6_continuous_train as train
from scripts.v6_cache import digest
from scripts.v6_continuous_data import (
    MODELS,
    PLAN,
    PLAN_PATH,
    load_signal,
    sessions,
    verify,
)
from scripts.v6_continuous_metrics import combine, controls, events, paired
from scripts.v6_continuous_train import (
    ARMS,
    CUES,
    HEADS,
    LAG,
    TRAIN,
    calibrate,
    evaluate,
    fingerprint,
    probabilities,
    team_ap,
    tracks,
    validation_score,
)

LOCK = PLAN_PATH.with_name("continuous_events_dev.json")
RESULT = PLAN_PATH.with_name("continuous_events_test.json")


def validation_only(split):
    if split != "validation":
        raise ValueError("Only development data allowed in selection")
    return split


def validate_freeze(records, root=HEADS):
    if set(records) != set(ARMS):
        raise ValueError("Missing comparison arm")
    for arm, row in records.items():
        name, kind = arm.split("_")
        script = Path(train.__file__)
        if (
            row["arm"] != arm
            or row["model"] != MODELS[name]["sha"]
            or row["plan"] != digest(PLAN_PATH)
            or row["sha"] != digest(root / (arm + ".pt"))
            or row["lag"] != (0 if kind == "native" else LAG)
            or row["script"] != digest(script)
            or row["selection"] != digest(script.with_name("v6_continuous_metrics.py"))
            or len(row["by_team"]) != PLAN["data"]["teams"]
            or set(row["by_team"]) != set(records["v5_native"]["by_team"])
            or row["dev"] != records[name + "_linear"]["dev"]
            or len(row["thresholds"]) != len(CUES)
            or any(c not in PLAN["selection"]["thresholds"] for c in row["thresholds"])
        ):
            raise ValueError(f"Inconsistent calibration {arm}")
        if kind != "native" and (
            row["train"] != records[name + "_linear"]["train"]
            or len(row["scores"]) != TRAIN["epochs"]
            or not np.isfinite(row["scores"]).all()
            or int(np.argmax(row["scores"])) + 1 != row["selected_epoch"]
            or validation_score(row["by_team"]) != max(row["scores"])
        ):
            raise ValueError(f"Inconsistent epoch selection {arm}")


def restore(row):
    data = torch.load(
        HEADS / (row["arm"] + ".pt"), map_location="cpu", weights_only=True
    )
    if any(row[k] != v for k, v in data["meta"].items()):
        raise ValueError("Mismatched fit metadata")
    cfg = data["config"]
    head = (
        torch.nn.Linear(cfg["width"], 2) if cfg["name"] == "native" else CueHead(**cfg)
    )
    head.load_state_dict(data["state"])
    return head.eval()


def calibration(row, split="validation"):
    dataset = tracks(validation_only(split), row["arm"].split("_")[0])
    if fingerprint(dataset) != row["dev"]:
        raise ValueError("Changed validation data")
    scores = evaluate(restore(row), dataset, row["lag"])
    if row["by_team"] != team_ap(scores) or row["thresholds"] != calibrate(scores):
        raise ValueError("Failed to replay development calibration")


def write_once(path, doc):
    raw = json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if path.exists():
        if raw != path.read_text():
            raise ValueError(f"Refusing to replace {path}")
        return
    with path.open("x") as f:
        f.write(raw)


def freeze():
    records = {k: json.loads((HEADS / (k + ".json")).read_bytes()) for k in ARMS}
    validate_freeze(records)
    for key, row in records.items():
        calibration(row)
        print(
            key,
            round(validation_score(row["by_team"]), 5),
            row["thresholds"],
            flush=True,
        )
    write_once(
        LOCK,
        {
            "arms": records,
            "evaluation": digest(Path(__file__)),
            "primary": PLAN["primary"],
        },
    )


def record_summary(scored, thresholds, lag):
    table = team_ap(scored)
    summary = {"by_team": table, "macro": validation_score(table), "events": {}}
    tolerance = PLAN["event"]
    for i, label in enumerate(CUES):
        data = {
            "ap": float(np.mean([v[i] for v in table.values()])),
            "threshold": thresholds[i],
        }
        for kind in ("aligned", "delivered"):
            data[kind] = {
                str(c): combine(
                    [
                        events(
                            y[:, i], p[:, i], thresholds[i], c, lag, kind == "delivered"
                        )
                        for _, y, p in scored
                    ]
                )
                for c in [tolerance["collar_ticks"], *tolerance["sensitivity_ticks"]]
            }
        summary["events"][label] = data
    return summary


def compare(a, b):
    if a["by_team"].keys() != b["by_team"].keys():
        raise ValueError("Different groups in paired test")
    config = PLAN["primary"]

    def values(record):
        arr = np.array([record["by_team"][k] for k in sorted(record["by_team"])])
        return np.column_stack([arr, arr.mean(axis=1)])

    left = values(a)
    right = values(b)
    return {
        key: paired(left[:, i], right[:, i], seed=config["seed"], draws=config["draws"])
        for i, key in enumerate([*CUES, "macro"])
    }


def segment_max(p, begin, end, lag, wall=False):
    lo = begin + lag
    hi = min(len(p), end if wall else end + lag)
    return p[lo:hi].max(0) if hi > lo else np.zeros(p.shape[1], dtype=p.dtype)


def segments(head, model, lag):
    from v6_spans import bounds

    grouped = {"aligned": [], "delivered": []}
    for rec in sessions("sbc"):
        hidden = load_signal(rec, model)
        scores = probabilities(head, hidden)
        path = Path(rec["folder"]) / (rec["meeting"] + ".jsonl")
        spans = []
        truth = []
        for line in path.read_text().splitlines():
            row = json.loads(line)
            interval = bounds(row, len(scores))
            if interval is not None:
                _, begin, end = interval
                spans.append((begin, end))
                truth.append(row["labels"][:2])
        for kind, items in grouped.items():
            predictions = [
                segment_max(scores, b, e, lag, kind == "delivered") for b, e in spans
            ]
            items.append((rec["meeting"], np.array(truth), np.array(predictions)))
    result = {}
    for key, items in grouped.items():
        labels = np.vstack([y for _, y, _ in items])
        if len(labels) != 8780 or (labels < 0).any():
            raise ValueError("Different Santa Barbara spans")
        table = {
            recording: [
                float(average_precision_score(classes, evidence))
                if classes.any()
                else 0.0
                for classes, evidence in zip(y.T, p.T, strict=True)
            ]
            for recording, y, p in items
        }
        scores = np.vstack([p for _, _, p in items])
        result[key] = {
            "by_team": table,
            "macro": validation_score(table),
            "examples": len(labels),
            "positives": labels.sum(0).tolist(),
            "pooled_ap": average_precision_score(labels, scores, average=None).tolist(),
            "empty_positive_recordings_ap_zero": np.sum(
                [y.sum(0) == 0 for _, y, _ in items], axis=0
            ).tolist(),
            "ap": np.mean(list(table.values()), axis=0).tolist(),
        }
    return result


def score():
    payload = json.loads(LOCK.read_bytes())
    if (
        payload["evaluation"] != digest(Path(__file__))
        or PLAN["primary"] != payload["primary"]
    ):
        raise ValueError("Changed evaluation protocol")
    validate_freeze(payload["arms"])
    result = {
        "lock": digest(LOCK),
        "primary": PLAN["primary"],
        "test": {},
        "sbc": {},
        "inputs": {},
    }
    primary, baseline = PLAN["primary"]["comparison"]
    for model in MODELS:
        data = tracks("test", model)
        result["inputs"][model] = fingerprint(data)
        for arm, row in payload["arms"].items():
            if arm.split("_")[0] != model:
                continue
            head = restore(row)
            scored = evaluate(head, data, row["lag"])
            outputs = {arm: scored}
            if arm == primary:
                for i, key in enumerate(["shift_5s", "past_5s"]):
                    outputs[key] = [(g, y, controls(p, 63)[i]) for g, y, p in scored]
            for key, values in outputs.items():
                summary = record_summary(values, row["thresholds"], row["lag"])
                print(key, round(summary["macro"], 5), flush=True)
                result["test"][key] = summary
            result["sbc"][arm] = segments(head, model, row["lag"])
        del data
    result["vs"] = {
        k: compare(result["test"][primary], record)
        for k, record in result["test"].items()
        if k != primary
    }
    result["transfer_vs"] = {
        timing: compare(result["sbc"][primary][timing], result["sbc"][baseline][timing])
        for timing in ["aligned", "delivered"]
    }
    write_once(RESULT, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["freeze", "score"])
    torch.set_num_threads(1)
    verify()
    (freeze if parser.parse_args().command == "freeze" else score)()
