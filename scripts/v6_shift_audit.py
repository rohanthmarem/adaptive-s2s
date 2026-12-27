import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from scripts import v6_zed as zed
from scripts import v6_zed_replay as replay
from scripts.v6_cache import digest

LOCAL = "guided_medium232_local"
CONTROLS = [
    "v5_local",
    replay.BENCHMARK,
    "guided_medium232_causal_prefix",
    "always_neutral",
    "guided_medium232",
]
OUTPUT = zed.DESIGN.with_name("zed_audit.json")


def error_parts(y, p, delay):
    if len(p) != len(y):
        if abs(len(p) - len(y)) != 1:
            raise ValueError("Unexpected recording times")
        p = np.concatenate([p, p[-1:]])[: len(y)]
    if delay:
        p = np.concatenate([np.repeat(np.eye(4)[[0]], delay, axis=0), p])[: len(y)]
    matrix = y.T @ np.eye(4)[p.argmax(1)] / y.sum()
    parts = {
        "miss": float(matrix[1:, 0].sum()),
        "false_alarm": float(matrix[0, 1:].sum()),
        "wrong_emotion": float(matrix[1:, 1:].sum() - matrix.diagonal()[1:].sum()),
    }
    parts["error"] = sum(parts.values())
    return parts


def score():
    lock = replay.seal()
    report = json.loads(replay.AUDIT.read_bytes())
    ids, samples, predictions, manifest = replay.predictions(lock)
    if manifest != report["predictions"] or report["source"] != digest(
        Path(replay.__file__)
    ):
        raise ValueError("Not the first predictions")
    with ZipFile(replay.ARCHIVE) as archive:
        rows, y, speakers = replay.references(
            ids, samples, json.loads(archive.read("ZED/ZED.json"))
        )
    kinds = np.array([events[0]["emo"] for _, _, events in rows])
    record = {
        "analysis": "post_hoc_paired_breakdown",
        "first": digest(replay.AUDIT),
        "model": LOCAL,
        "lags": {},
    }
    for delay, field in [(0, "EDER"), (1, "late")]:
        by_arm = {}
        vectors = {}
        for arm, p in predictions.items():
            pieces = [error_parts(r, a, delay) for r, a in zip(y, p, strict=True)]
            means = {k: float(np.mean([s[k] for s in pieces])) for k in pieces[0]}
            if abs(means["error"] - report["arms"][arm][field]) > 1.0e-10:
                raise ValueError("Original scores changed")
            vectors[arm] = np.array([s["error"] for s in pieces])
            by_arm[arm] = means
        comparisons = {}
        for name in CONTROLS:
            contrast = zed.paired(vectors[LOCAL], vectors[name], speakers)
            delta = vectors[LOCAL] - vectors[name]
            per_speaker = [
                float(np.mean(delta[np.asarray(speakers) == s])) for s in sorted(set(speakers))
            ]
            contrast["better_speakers"] = sum(v < -1e-9 for v in per_speaker)
            contrast["tied_speakers"] = sum(abs(v) <= 1e-9 for v in per_speaker)
            contrast["event_types"] = {
                e: zed.paired(
                    vectors[LOCAL][kinds == e],
                    vectors[name][kinds == e],
                    np.asarray(speakers)[kinds == e],
                )
                for e in zed.LABELS[1:]
            }
            comparisons[name] = contrast
        record["lags"][str(delay)] = {"by_arm": by_arm, "local_minus": comparisons}
    replay.study.save_json(OUTPUT, record)
    return record


if __name__ == "__main__":
    report = score()
    for delay, info in report["lags"].items():
        for arm, delta in info["local_minus"].items():
            print(delay, arm, delta["mean"], delta["ci95"])
