import argparse
import json
import math
from pathlib import Path

from scripts.v6_listener_focus import PRIMARY, SHUFFLE

EVIDENCE = Path("experiments/encoder_v6")
OLD = EVIDENCE / "listener_transfer.json"


def compare(original, rerun, candidate):
    from v6_ivie_bench import summary

    records = original["transfer"]["per_recording"]
    if original != rerun or records.keys() != candidate.keys():
        raise ValueError("Legacy listener comparison changed")
    result = {}
    for name, row in candidate.items():
        if set(row) != {"duration", "timing", PRIMARY, SHUFFLE, "prevalence"} or not all(
            math.isfinite(value) and 0 <= value <= 1 for value in row.values()
        ):
            raise ValueError("Missing or invalid listener prediction")
        if any(row[k] != records[name][k] for k in ("duration", "prevalence")):
            raise ValueError("Mismatched word times")
        result[name] = {
            "duration": row["duration"],
            "original": records[name][PRIMARY],
            "old_timing": records[name]["timing"],
            "timing": row["timing"],
            "new": row[PRIMARY],
            "shifted": row[SHUFFLE],
        }
    return summary(result, "original")


def calibrated(encoder, root, evidence):
    from adaptive_s2s.focus_cue import FocusCue
    from adaptive_s2s.word_focus import FEATURES, WordFocus, encoder_digest
    from scripts.v6_listener_calibrate import CONFIG, DESIGN, LOCK, digest

    saved = root / "calibration.json"
    expected = json.loads(evidence.read_bytes())
    if json.loads(saved.read_bytes()) != expected:
        raise ValueError("Unknown emphasis calibration")
    files = expected["heads"]
    inputs = expected["inputs"]
    if (
        inputs["graph"] != encoder_digest(encoder)
        or inputs["readout"] != digest(encoder / "readout.pt")
        or inputs["protocol"] != digest(DESIGN)
        or inputs["training"] != digest(LOCK)
        or set(files)
        != {"focus.npz", "timing.npz", *(key + ".json" for key in CONFIG["rates"])}
        or any(digest(root / file) != sha for file, sha in files.items())
    ):
        raise ValueError("Encoder and reader heads do not match calibration")
    heads = {
        PRIMARY: WordFocus.load(root / "focus.npz", encoder),
        "timing": WordFocus.load(root / "timing.npz", encoder),
    }
    if heads["timing"].weights[FEATURES:].any():
        raise ValueError("Uncontrolled timing-only model")
    profiles = {
        key: FocusCue.load(root / f"{key}.json", encoder) for key in CONFIG["rates"]
    }
    return heads, profiles


def run(encoder, root, evidence):
    import numpy as np
    import torch
    from v6_ivie import WORK, points, verify
    from v6_ivie_bench import audio, encode, summary, word_labels

    from adaptive_s2s.affect_runtime import AffectRuntime
    from scripts import v6_listener_transfer as prior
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
    keys = free(verify(WORK))
    words = timings(keys, generate=False)
    original = json.loads(OLD.read_bytes())
    if digest(CLOCK) != original["timings"]:
        raise ValueError("Different CTC alignment")
    old, new = "alpha157", "gamma232"
    engines = {old: AffectRuntime.load(TICKS), new: AffectRuntime.load(encoder)}
    systems = {old: read_heads(), new: calibrated(encoder, root, evidence)}
    records = {key: {} for key in engines}
    coverage = {}
    fields = SPEC["replay"]["retention"]
    gates = {
        name: {k: np.zeros(len(fields), dtype=int) for k in profiles}
        for name, (_, profiles) in systems.items()
    }
    for key in keys:
        with torch.inference_mode():
            states, _ = encode(audio(WORK, key), engines)
        marks = points((WORK / f"labels/{key}.pms").read_bytes())
        spans = [(a, b) for _, a, b in words[key]]
        y, _, mask = word_labels(spans, marks)
        for name, (heads, profiles) in systems.items():
            hidden = states[name]
            predictions = projections(heads, words[key], hidden)
            records[name][key], labels = score(words[key], predictions, marks)
            if coverage.setdefault(key, labels) != labels:
                raise ValueError("Different target words")
            alerts = prior.replay(profiles, words[key], hidden, y, mask)
            for level, counts in alerts.items():
                gates[name][level] += counts
    totals = {
        name: {
            k: dict(zip(fields, values.tolist(), strict=True))
            for k, values in levels.items()
        }
        for name, levels in gates.items()
    }
    baseline = {
        "design": digest(DESIGN),
        "code": digest(Path(prior.__file__)),
        "timings": digest(CLOCK),
        "calibration": digest(DESIGN.with_name("listener_calibration.json")),
        "matched": len(keys),
        "transfer": summary(records[old], "timing"),
        "recording_peak": totals[old],
    }
    return {
        "scope": "ivie_spontaneous_reused",
        "baseline": digest(OLD),
        "code": digest(Path(__file__)),
        "calibration": digest(evidence),
        "timings": digest(CLOCK),
        "paired": compare(original, baseline, records[new]),
        "vs_timing": summary(records[new], "timing")["models"][PRIMARY],
        "recording_peak": totals,
        "coverage": coverage,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    work = Path("out/encoder_v6")
    report = run(
        work / "gamma232",
        work / "libri_prom/profiles/gamma232",
        EVIDENCE / "gamma232_focus.json",
    )
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        report["paired"]["models"]["new"], report["vs_timing"], report["recording_peak"]
    )
