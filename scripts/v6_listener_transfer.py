import argparse
import json
from pathlib import Path

import numpy as np

from adaptive_s2s.focus_cue import peak


def alert(codes, threshold, active, labels):
    if not len(codes) == len(labels) == len(active):
        raise ValueError("Mismatched word masks")
    if np.count_nonzero(active) < 2:
        return (0, 0, 0, 0)
    best = peak(value if keep else 0 for value, keep in zip(codes, active, strict=True))
    if best is None:
        return (1, 0, 0, 0)
    index, gap = best
    if gap <= threshold:
        return (1, 1, 0, 0)
    return (1, 1, 1, int(labels[index]))


def compare_previous(previous, coverage, scores):
    original = previous["transfer"]["per_recording"]
    if previous["coverage"] != coverage or scores.keys() != original.keys():
        raise ValueError("Different conversations or missing word locations")
    for key, row in original.items():
        if row != {k: v for k, v in scores[key].items() if k != "timing"}:
            raise ValueError("Transfer baseline changed")


def replay(profiles, decoded, hidden, labels, active):
    saved = None
    result = {}
    for name, cue in profiles.items():
        words = [
            {"text": word, "start": a / 50, "end": b / 50} for word, a, b in decoded
        ]
        trace = {"words": words, "audio_ms": 80 * len(hidden), "delay_ms": 160}
        cue.annotate(trace, hidden)
        codes = [r.get("focus_id", 0) for r in words]
        if saved is not None and codes != saved:
            raise ValueError("Threshold changed the raw projection")
        saved = codes
        result[name] = alert(codes, cue.threshold, active, labels)
    return result


def run():
    import torch
    from v6_ivie import WORK, points, verify
    from v6_ivie_bench import audio, encode, summary, word_labels

    from adaptive_s2s.affect_runtime import AffectRuntime
    from scripts.v6_libri_features import TICKS
    from scripts.v6_listener_calibrate import DESIGN, SPEC, digest, read_heads
    from scripts.v6_listener_conversation import (
        CLOCK,
        free,
        projections,
        score,
        timings,
    )

    torch.set_num_threads(1)
    base = DESIGN.with_name("listener_conversation.json")
    if digest(base) != SPEC["starting_point"]["listener_conversation"]:
        raise ValueError("Changed transfer test")
    original = json.loads(base.read_bytes())
    keys = free(verify(WORK))
    words = timings(keys, generate=False)
    if digest(CLOCK) != original["timings"]:
        raise ValueError("Different CTC alignment")
    heads, profiles = read_heads()
    engine = AffectRuntime.load(TICKS)
    results, coverage = {}, {}
    gates = {name: np.zeros(4, dtype=int) for name in profiles}
    for key in keys:
        with torch.inference_mode():
            states, _ = encode(audio(WORK, key), {"alpha157": engine})
        hidden = states["alpha157"]
        predicted = projections(heads, words[key], hidden)
        marks = points((WORK / f"labels/{key}.pms").read_bytes())
        results[key], coverage[key] = score(words[key], predicted, marks)
        spans = [(a, b) for _, a, b in words[key]]
        y, _, mask = word_labels(spans, marks)
        for name, counts in replay(profiles, words[key], hidden, y, mask).items():
            gates[name] += counts
    compare_previous(original, coverage, results)
    fields = SPEC["replay"]["retention"]
    return {
        "design": digest(DESIGN),
        "code": digest(Path(__file__)),
        "timings": digest(CLOCK),
        "calibration": digest(DESIGN.with_name("listener_calibration.json")),
        "matched": len(keys),
        "transfer": summary(results, "timing"),
        "recording_peak": {
            name: dict(zip(fields, total.tolist(), strict=True))
            for name, total in gates.items()
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    report = run()
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["transfer"]["models"]["listeners"], report["recording_peak"])
