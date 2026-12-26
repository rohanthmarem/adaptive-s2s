import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from train_v6 import digest
from v6_conversations import file_for, inventory

from adaptive_s2s.affect_runtime import AffectRuntime
from adaptive_s2s.delivery_model import RATE, SAMPLES


def quantiles(ms):
    return dict(zip(("p50", "p95", "p99"), np.percentile(ms, [50, 95, 99]).tolist(), strict=True))


def history(state, limit):
    if not limit:
        return state
    if state[0].ndim == 4:
        if state[1].shape[2] <= limit:
            return state
        return (state[0], *(layer[:, :, -limit:].copy() for layer in state[1:]))
    k, v, conv = state
    if k.shape[3] <= limit:
        return state
    return k[:, :, :, -limit:].copy(), v[:, :, :, -limit:].copy(), conv


def profile(model, audio, limit):
    stream = model.stream()
    latency = []
    results = []
    summaries = []
    for count, tick in enumerate(audio.reshape(-1, SAMPLES), start=1):
        begin = time.perf_counter_ns()
        stream.push(tick)
        stream.state = history(stream.state, limit)
        latency.append((time.perf_counter_ns() - begin) / 1e6)
        seconds = count * SAMPLES / RATE
        if count % 125 == 0 or count == 25:
            start = time.perf_counter_ns()
            p = stream.predict(count)
            endpoint = (time.perf_counter_ns() - start) / 1e6
            results.append(list(p["probs"].values()))
            summaries.append(dict(seconds=seconds, cache_bytes=sum(v.nbytes for v in stream.state),
                                  readout_ms=endpoint, tick_ms=quantiles(latency[-125:])))
    output = np.array(results)
    hidden = torch.cat(stream.segments, dim=1).numpy()
    return dict(history_ticks=limit or None, total_ticks=len(latency), tick_ms=quantiles(latency),
                hidden_sha=hashlib.sha256(hidden).hexdigest(), predictions_sha=hashlib.sha256(output).hexdigest(),
                windows=summaries), output


def run(args):
    files = [file_for(r) for r in inventory()[0] if r["source"] == "ami"]
    wave, rate = sf.read(files[0], frames=RATE * args.seconds, dtype="float32", always_2d=True)
    if rate != RATE or len(wave) != RATE * args.seconds:
        raise ValueError("Need a complete 16 kHz training recording")
    audio = np.ascontiguousarray(wave.mean(1))
    report = {"wave_sha": hashlib.sha256(audio).hexdigest(), "seconds": args.seconds,
              "frame_ms": SAMPLES * 1000 // RATE, "threads": 1, "models": {}}
    matched = {}
    for path in args.models:
        if path.name in report["models"]:
            raise ValueError("Benchmark names must be distinct")
        model = AffectRuntime.load(path)
        model.stream().complete(audio[: SAMPLES * 20]).predict(20)
        trials = []
        reference = None
        for cap in [0, *args.limits]:
            stats, predictions = profile(model, audio, cap)
            if args.equivalent:
                key = (stats["hidden_sha"], stats["predictions_sha"])
                if matched.setdefault(cap, key) != key:
                    raise ValueError(f"Changed hidden states or readout for {path.name} at cache length {cap}")
            if reference is None:
                reference = predictions
            stats.update(max_delta=float(np.max(np.abs(reference - predictions))),
                         argmax_changes=int((reference.argmax(1) != predictions.argmax(1)).sum()))
            print(path.name, cap, stats["tick_ms"], stats["max_delta"], flush=True)
            trials.append(stats)
        report["models"][path.name] = dict(sha={n: digest(path / n) for n in ("readout.pt", "ticks.onnx")},
                                          trials=trials)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+", type=Path)
    p.add_argument("--seconds", type=int, default=60)
    p.add_argument("--limits", type=int, nargs="*", default=[128])
    p.add_argument("--equivalent", action="store_true")
    p.add_argument("--out", required=True, type=Path)
    options = p.parse_args()
    if options.seconds < 10 or options.seconds % 10 or any(c < 1 for c in options.limits):
        p.error("Use multiples of 10 seconds and positive cache lengths")
    torch.set_num_threads(1)
    run(options)
