from __future__ import annotations

import hashlib
import json
from math import floor
from pathlib import Path

from .schedule import PACKET, PERIOD

ROOT = Path("experiments/decode/live_asr/gamma")
PLAYBACK = Path("out/encoder_v6/replies/playback")
CALLS = Path("experiments/encoder_v6/audio_call_predictions.json")


def calls():
    manifest = json.loads(CALLS.read_bytes())
    source = json.dumps(manifest["source"], sort_keys=True, separators=(",", ":"), allow_nan=False)
    identity = hashlib.sha256(source.encode()).hexdigest()
    seen = set()
    for block in (1, 8):
        for path in sorted((PLAYBACK / f"block{block}").glob("*/attempt.json")):
            attempt = json.loads(path.read_bytes())
            if (
                attempt["source"] != identity or attempt["block"] != block
                or attempt["arm"] != "stream_int8" or attempt["index"] in seen
                or not (path.parent / "completed.json").is_file()
            ):
                raise ValueError("Unexpected playback record")
            seen.add(attempt["index"])
            receipt = json.loads((path.parent / "completed.json").read_bytes())
            body = (path.parent / "turns.json").read_bytes()
            if hashlib.sha256(body).hexdigest() != receipt["files"]["turns.json"]:
                raise ValueError("Changed turn timing receipt")
            record = json.loads(body)
            (turn,) = [t for t in record["streaming_turns"] if t["status"] == "ok"]
            seconds = turn["seconds"]
            stop, flush, align = (seconds[k] * 1000 for k in ("stop", "flush", "align"))
            yield turn["received"], stop, stop - flush - align, flush, align
    if len(seen) != 50:
        raise ValueError("Expected both development blocks")


def meetings():
    files = json.loads((ROOT / "recovery/confirmation.json").read_bytes())["files"]
    for block in (0, 1):
        path = ROOT / "recovery/confirmation" / f"{block}_gamma_text.jsonl"
        if hashlib.sha256(path.read_bytes()).hexdigest() != files[str(path)]:
            raise ValueError("Changed AMI train timing receipt")
        with path.open() as records:
            next(records)
            for line in records:
                row = json.loads(line)
                if not row["costs"]["paced"]:
                    raise ValueError("Expected wall-paced AMI train evidence")
                ms = row["ms"]
                yield row["samples"], ms["ready"], ms["tail"], ms["flush"], row["costs"]["alignment"]


def quantiles(values):
    values = sorted(values)
    result = {}
    for name, q in (("p50", 0.5), ("p95", 0.95), ("max", 1.0)):
        i = (len(values) - 1) * q
        a = values[floor(i)]
        b = values[min(floor(i) + 1, len(values) - 1)]
        result[name] = round(a + (b - a) * (i - floor(i)), 2)
    return result


def describe(rows, n, clocks):
    ordered = sorted(rows, key=lambda r: r[1], reverse=True)
    if len(ordered) != n:
        raise ValueError("Wrong historical denominator")
    result = {}
    for group in ("all", "within_32ms", "outside_32ms"):
        selected = []
        for i, (samples, *ms) in enumerate(ordered):
            phase = samples % PERIOD
            near = min(phase, PERIOD - phase) <= PACKET
            if group == "all" or (group == "within_32ms") == near:
                selected.append((i, ms))
        result[group] = {
            "n": len(selected), "slowest_five": sum(i < 5 for i, _ in selected),
            "ms": {name: quantiles(v[j] for _, v in selected) for j, name in enumerate(clocks)},
        }
    return result


def evidence():
    return {
        "development_stream_int8": describe(calls(), 50, ("stop", "stop_minus_flush_and_align", "flush", "align")),
        "ami_scenario_train": describe(meetings(), 119, ("ready", "tail", "flush_including_alignment", "alignment")),
    }


if __name__ == "__main__":
    print(json.dumps(evidence(), sort_keys=True, indent=2))
