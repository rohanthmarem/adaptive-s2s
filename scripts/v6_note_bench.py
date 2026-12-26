import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import soundfile as sf
import torch
from prepare_conversation import ANNOTATIONS, BASE, DIGEST
from sklearn.metrics import average_precision_score
from v6_boundaries import fingerprint, intervals
from v6_conversations import file_for
from v6_latency import history, quantiles
from v6_local_events import EVENTS, annotations, labels
from v6_spans import checked_entries

from adaptive_s2s.acoustic_tokens import TICK_MS
from adaptive_s2s.affect_runtime import AffectRuntime
from adaptive_s2s.delivery_model import RATE, SAMPLES
from adaptive_s2s.rolling_affect import RollingAffect
from adaptive_s2s.types import Word

STRIDES = {"rolling": 16, "stride32": 32}
MODES = ("turn", "cap128", *STRIDES)


def select(rows, split, ticks):
    teams = {}
    for row in sorted(rows, key=lambda r: r["meeting"]):
        if row["source"] == "ami_scenario" and row["split"] == split and row["ticks"] >= ticks:
            teams.setdefault(row["team"], row)
    return list(teams.values())


def recording(row, ticks):
    archive_path = BASE / ANNOTATIONS
    if fingerprint(archive_path) != DIGEST:
        raise ValueError("Unexpected AMI annotation archive")
    wave, rate = sf.read(file_for(row), frames=ticks * SAMPLES, always_2d=True, dtype="float32")
    if rate != RATE or len(wave) != ticks * SAMPLES:
        raise ValueError("Incomplete or misaligned audio")
    folder, name = Path(row["folder"]), row["meeting"] + ".npy"
    with ZipFile(archive_path) as archive:
        tags = annotations(archive, row)
        target = labels(np.load(folder / "events" / name), np.load(folder / "overlap" / name),
                        tags, row["has_disfluency"])
        words = [Word(text, start, stop) for start, stop, kind, _, text in intervals(archive, row, Counter())
                 if kind == "word" and stop <= ticks * TICK_MS / 1000]
    if len(target) < ticks:
        raise ValueError("Missing AMI labels")
    return np.ascontiguousarray(wave.mean(1)), words, target[:ticks]


def event_metrics(trace, target):
    tokens = trace["tokens"]
    delay = trace["delay_ms"]
    if len(tokens) * TICK_MS + delay != len(target) * TICK_MS:
        raise ValueError("Unexpected delayed tail")
    for i, token in enumerate(tokens):
        if (token["start_ms"] != i * TICK_MS or token["end_ms"] != (i + 1) * TICK_MS
                or token["available_ms"] != token["end_ms"] + delay):
            raise ValueError("Incorrect acoustic timestamps")
    for word in trace["words"]:
        if affect := word.get("affect"):
            stop = affect["pool_end_ms"]
            if not affect["pool_start_ms"] < stop <= word["end"] * 1000 + 1e-6:
                raise ValueError("Readout outside word prefix")
    positions = np.array([i for i, t in enumerate(tokens) if "event_scores" in t], dtype=int)
    if not len(positions) or not np.array_equal(positions, np.arange(positions[0], len(tokens))):
        raise ValueError("Missing event coverage")
    result = {}
    for index, name in enumerate(EVENTS):
        y = target[positions, index]
        scores = np.array([tokens[i]["event_scores"][name] for i in positions])
        valid = y >= 0
        ap = float(average_precision_score(y[valid], scores[valid])) if np.any(y == 1) else None
        result[name] = {"ap": ap, "ticks": int(valid.sum()), "positives": int((y == 1).sum())}
    return result


@torch.inference_mode()
def trial(runtime, wave, words, target, mode):
    rolling = mode in STRIDES
    stream = RollingAffect(runtime, STRIDES[mode]) if rolling else runtime.stream()
    duration, peak = [], 0
    for tick in wave.reshape(-1, SAMPLES):
        start = time.perf_counter_ns()
        stream.push(tick)
        if mode == "cap128":
            stream.state = history(stream.state, 128)
        duration.append((time.perf_counter_ns() - start) / 1e6)
        lanes = stream.active if rolling else [stream]
        peak = max(peak, sum(a.nbytes for lane in lanes for a in lane.state))
    start = time.perf_counter_ns()
    if rolling:
        trace = stream.timeline(words, runtime.units)
    else:
        trace = runtime.timeline(torch.cat(stream.segments, 1)[0], words, runtime.units)
    readout = (time.perf_counter_ns() - start) / 1e6
    details = event_metrics(trace, target)
    total = sum(duration) + readout
    return {"ticks": len(target), "tick_ms": quantiles(duration), "max_state_bytes": peak,
            "first_minute_ms": quantiles(duration[:750]), "last_minute_ms": quantiles(duration[-750:]),
            "readout_ms": readout, "compute_ms": total, "rtf": total / (len(duration) * TICK_MS),
            "tokens": len(trace["tokens"]), "words": len(words), "events": details,
            "words_scored": sum("affect" in word for word in trace["words"])}


def benchmark(args):
    torch.set_num_threads(1)
    ticks = args.seconds * RATE // SAMPLES
    split = "test" if args.test else "validation"
    runtime = AffectRuntime.load(args.model)
    if runtime.units is None or runtime.units.events is None:
        raise ValueError("Select a packaged model with a bound event vocabulary")
    model = {n: fingerprint(args.model / n) for n in ["ticks.onnx", "readout.pt"]}
    report = {"model": model, "seconds": args.seconds, "split": split, "threads": 1, "meetings": []}
    rows = select(checked_entries(), split, ticks)
    if len(rows) < args.teams:
        raise ValueError("Insufficient teams")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for i, row in enumerate(rows[:args.teams]):
        wave, words, target = recording(row, ticks)
        runtime.stream().complete(wave[:SAMPLES * 32]).predict(32)
        measurements = {"team": row["team"], "meeting": row["meeting"], "modes": {},
                        "wave_sha": hashlib.sha256(wave).hexdigest(), "target_sha": hashlib.sha256(target).hexdigest()}
        start = i % len(args.modes)
        for mode in args.modes[start:] + args.modes[:start]:
            result = trial(runtime, wave, words, target, mode)
            print(row["meeting"], mode, result["tick_ms"], result["events"]["filled_pause"], flush=True)
            measurements["modes"][mode] = result
        report["meetings"].append(measurements)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--seconds", type=int, default=600)
    parser.add_argument("--teams", type=int, default=1)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    if options.seconds < 2 or options.seconds % 2 or options.teams < 1 or len(set(options.modes)) != len(options.modes):
        parser.error("Use positive team counts, even durations and unique modes")
    benchmark(options)
