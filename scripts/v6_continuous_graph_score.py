import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from adaptive_s2s import event_evidence
from adaptive_s2s.event_stream import EventProfile
from scripts import v6_continuous_delivery as delivery
from scripts import v6_continuous_score as original
from scripts.v6_cache import digest
from scripts.v6_continuous_data import sessions, verify
from scripts.v6_continuous_graph import BUNDLE, load, paths
from scripts.v6_continuous_train import (
    CUES,
    HEADS,
    LAG,
    probabilities,
    validation_score,
)

ARM = "small_temporal"
REPORT = delivery.HELD.with_name("continuous_graph.json")
DEST = HEADS / "event_head.json"


def profile_cuts(cuts, results):
    if set(results) != {"validation", "test"}:
        raise ValueError("Require both verification splits")
    return tuple(
        cut
        if cut is not None
        and all(result["alerts"][cue]["passes"] for result in results.values())
        else None
        for cue, cut in zip(CUES, cuts, strict=True)
    )


def score_calls(records, cuts, row):
    summary = original.record_summary(records, row["thresholds"], LAG)
    observed = {}
    for i, (key, cut) in enumerate(zip(CUES, cuts, strict=True)):
        events = delivery.summarize(
            [(k, y[:, i], p[:, i]) for k, y, p in records], cut, LAG
        )
        observed[key] = {
            "cut": cut,
            "metrics": events,
            "intervals": delivery.intervals(events),
            "passes": delivery.qualifies(events),
        }
    return {"metrics": summary, "alerts": observed}


def score_meetings(head, split, cuts, row):
    records = []
    for meeting in sessions(split):
        file = Path(meeting["folder"]) / "events" / (meeting["meeting"] + ".npy")
        y = np.load(file)
        p = probabilities(head, load(meeting))
        if y.shape != p.shape or not np.isin(y, [-1, 0, 1]).all():
            raise ValueError("Misaligned int8 event data")
        records.append((meeting["team"], y[:-LAG], p[LAG:]))
    return score_calls(records, cuts, row)


def score_transfer(head):
    from v6_spans import bounds

    tables = {"aligned": {}, "delivered": {}}
    count = 0
    for meeting in sessions("sbc"):
        name = meeting["meeting"]
        s = probabilities(head, load(meeting))
        data = []
        for line in (
            (Path(meeting["folder"]) / (name + ".jsonl")).read_text().splitlines()
        ):
            row = json.loads(line)
            period = bounds(row, len(s))
            if period is not None:
                data.append((period[1], period[2], row["labels"][:2]))
        y = np.asarray([label for _, _, label in data])
        if not np.isin(y, [0, 1]).all():
            raise ValueError("Expected fully rated transfer spans")
        count += len(y)
        for key, table in tables.items():
            scores = np.stack(
                [
                    original.segment_max(s, a, b, LAG, key == "delivered")
                    for a, b, _ in data
                ]
            )
            table[name] = [
                float(average_precision_score(ref, pred)) if ref.any() else 0.0
                for ref, pred in zip(y.T, scores.T, strict=True)
            ]
    if count != 8780:
        raise ValueError("Unexpected SBC sample count")
    return {
        k: {
            "by_team": t,
            "ap": np.mean(list(t.values()), axis=0).tolist(),
            "macro": validation_score(t),
            "examples": count,
        }
        for k, t in tables.items()
    }


def run():
    verify()
    lock = json.loads(original.LOCK.read_bytes())
    original.validate_freeze(lock["arms"])
    base = json.loads(original.RESULT.read_bytes())
    freeze = json.loads(delivery.FREEZE.read_bytes())
    held = json.loads(delivery.HELD.read_bytes())
    inputs = held["inputs"]
    if (
        inputs["freeze"] != digest(delivery.FREEZE)
        or inputs["calibration"] != digest(original.LOCK)
        or inputs["implementation"] != digest(Path(delivery.__file__))
        or inputs["rule"] != digest(Path(event_evidence.__file__))
        or inputs["plan"] != digest(delivery.PLAN)
        or lock["evaluation"] != digest(Path(original.__file__))
        or base["lock"] != inputs["calibration"]
    ):
        raise ValueError("Changed calibration or reference")
    row = lock["arms"][ARM]
    head = original.restore(row)
    cuts = [freeze["results"][ARM][k]["cut"] for k in CUES]
    readings = {s: score_meetings(head, s, cuts, row) for s in ["validation", "test"]}
    transfer = score_transfer(head)
    for s, x in readings.items():
        print(
            s,
            round(x["metrics"]["macro"], 6),
            [v["metrics"]["matched"] for v in x["alerts"].values()],
            flush=True,
        )
    handoff = profile_cuts(cuts, readings)
    profile = EventProfile.record(BUNDLE, HEADS / (ARM + ".pt"), handoff)
    report = {
        "profile": profile,
        "freeze": digest(delivery.FREEZE),
        "reference": digest(original.RESULT),
        "implementation": digest(Path(__file__)),
        "inputs": {
            m["meeting"]: digest(paths(m)[1])
            for split in ["validation", "test", "sbc"]
            for m in sessions(split)
        },
        "meetings": readings,
        "vs": {
            k: original.compare(readings["test"]["metrics"], base["test"][k])
            for k in (ARM, "v5_temporal", "large_temporal")
        },
        "transfer": transfer,
        "transfer_vs": {
            k: {
                kind: original.compare(t, base["sbc"][k][kind])
                for kind, t in transfer.items()
            }
            for k in (ARM, "v5_temporal")
        },
    }
    original.write_once(REPORT, report)
    original.write_once(DEST, profile)
    profile = EventProfile.load(DEST, BUNDLE)
    print(DEST, profile.cuts)


if __name__ == "__main__":
    torch.set_num_threads(1)
    run()
