import argparse
import json
import wave
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from scripts.v6_rhapsodie import (
    DESIGN,
    ROOT,
    SPEC,
    WORK,
    combine,
    differences,
    digest,
    inventory,
    verify,
)


def durations(source):
    with wave.open(source) as handle:
        scale = handle.getsampwidth() * handle.getnchannels()
        count = sum(len(block) for block in iter(lambda: handle.readframes(65536), b""))
        if count % scale:
            raise ValueError("Partial PCM frame")
        return (
            handle.getnframes() / handle.getframerate(),
            count / scale / handle.getframerate(),
        )


def sensitivity(data, clocks):
    if set(data) != set(clocks):
        raise ValueError("Missing audio")
    cfg = SPEC["primary"]
    matches = {
        name: row["ap"][cfg["task"]]
        for name, row in data.items()
        if row["domain"] == cfg["domain"]
    }
    truncated = {
        name: {
            "declared_seconds": a,
            "available_seconds": b,
            "outside": data[name]["coverage"].get("outside", 0),
        }
        for name, (a, b) in clocks.items()
        if abs(a - b) > 0.001
    }
    scores = {name: values for name, values in matches.items() if name not in truncated}
    model, control = cfg["comparison"]
    diff = np.array([row[model] - row[control] for row in matches.values()])
    if len(diff) < 2:
        raise ValueError("Leave-one-recording-out needs at least two examples")
    loo = (diff.sum() - diff) / (len(diff) - 1)
    return {
        "truncated": truncated,
        "untruncated": {
            "recordings": len(scores),
            "vs_timing": differences(scores, control),
        },
        "leave_one_recording_out": {
            "n": len(diff),
            "min": float(loo.min()),
            "max": float(loo.max()),
        },
    }


def run():
    verify()
    path = ROOT / "rhapsodie.json"
    previous = json.loads(path.read_bytes())
    if previous["design"] != digest(DESIGN) or previous["code"] != digest(
        Path(__file__).with_name("v6_rhapsodie.py")
    ):
        raise ValueError("Source has changed")
    records, clocks = {}, {}
    with (
        ZipFile(WORK / "Rhap-meta.zip") as meta,
        ZipFile(WORK / "Rhap-proso-all-textgrids.zip") as labels,
        ZipFile(WORK / "Rhap-sound-wav.zip") as waves,
    ):
        for name, (_, subset) in inventory(meta, labels, waves).items():
            stored = json.loads((WORK / "focus" / (name + ".json")).read_bytes())
            if stored["source"] != name or any(
                previous[key] != value for key, value in stored["hashes"].items()
            ):
                raise ValueError("Cache mismatch")
            records[name] = {"domain": subset, **stored["record"]}
            with waves.open(name + ".wav") as src:
                clocks[name] = durations(src)
    if previous["results"] != combine(records):
        raise ValueError("Cannot reproduce original results")
    return {
        "original": digest(path),
        "audit": digest(Path(__file__)),
        "status": "post_hoc",
        "verified": len(records),
        **sensitivity(records, clocks),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run()
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        result["truncated"],
        result["untruncated"]["vs_timing"]["listeners"],
        result["leave_one_recording_out"],
    )
