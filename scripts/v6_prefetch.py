import argparse
import json
import time
from itertools import permutations
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from v6_turns import BASE, RATE, SPEC, WORK, Pauses, audio, fingerprint, smart_turn

from adaptive_s2s.affect_runtime import AffectRuntime
from inkling_duplex.live import SharedASR, should_prefetch
from inkling_duplex.speech import WhisperWordRecognizer

MODES = ("off", "always", "predicted")
SEED = 20261226


def selection(rows, count):
    rng = np.random.default_rng(SEED)
    schedules = list(permutations(MODES))
    for name in sorted({r["meeting"] for r in rows}):
        candidates = [r for r in rows if r["meeting"] == name]
        if not 1 <= count <= len(candidates):
            raise ValueError("Require the same positive sample count from each meeting")
        indices = rng.choice(len(candidates), count, replace=False)
        rng.shuffle(schedules)
        for i, index in enumerate(indices):
            yield candidates[index], schedules[i % len(schedules)]


def replay(recognizer, turn, probability, wave, mode):
    pending = SharedASR(recognizer)
    end = len(wave) / RATE
    cpu = time.process_time()
    start = time.perf_counter()
    try:
        requested = should_prefetch(mode, probability) and pending.prefetch(0, end, wave)
        p, _ = turn(wave)
        confirmed = p >= 0.5
        answer = pending.recognize(0, end, wave) if confirmed else None
        elapsed = 1000 * (time.perf_counter() - start)
    finally:
        pending.close()
    return {
        "answer": answer,
        "confirmed": confirmed,
        "requested": requested,
        "hit": bool(pending.prefetch_hits),
        "calls": pending.calls,
        "elapsed_ms": elapsed,
        "cpu_ms": 1000 * (time.process_time() - cpu),
    }


def validate(results):
    for arm in MODES[1:]:
        if any(results[arm][key] != results["off"][key] for key in ("answer", "confirmed")):
            raise ValueError("Speculation changed the accepted text, word times or endpoint")


def summarize(results):
    accepted = [r for r in results if r["off"]["confirmed"]]
    if not accepted:
        raise ValueError("No accepted pauses")
    timings = {k: np.array([r[k]["elapsed_ms"] for r in accepted]) for k in MODES}
    summary = {}
    for mode in MODES:
        delta = timings[mode] - timings["off"]
        summary[mode] = {
            "requests": sum(r[mode]["requested"] for r in results),
            "calls": sum(r[mode]["calls"] for r in results),
            "hits": sum(r[mode]["hit"] for r in results),
            "process_cpu_s": sum(r[mode]["cpu_ms"] for r in results) / 1000,
            "accepted_wall_p50_p95_ms": np.quantile(timings[mode], [0.5, 0.95]).tolist(),
            "accepted_paired_median_delta_ms": float(np.median(delta)),
            "accepted_faster": int((delta < 0).sum()),
        }
    return {"n": len(results), "accepted": len(accepted), "models": summary}


def run(args):
    data = Pauses(WORK, "test" if args.test else "validation")
    runtime = AffectRuntime.load(args.encoder)
    if runtime.speaker_change is None:
        raise ValueError("This comparison requires a speaker-change projection")
    turn = smart_turn()
    recognizer = WhisperWordRecognizer()
    checks = list(selection(data.rows, args.count))
    results = []
    for i, (row, schedule) in enumerate(checks):
        path = BASE / "ami_scenario" / "audio_samples" / (row["meeting"] + ".Mix-Headset.wav")
        with sf.SoundFile(path) as f:
            wave = audio(f, row["stop"])
        if i == 0:
            for mode in MODES:
                replay(recognizer, turn, 1.0, wave, mode)
            recognizer.words(wave)
        stream = runtime.stream().complete(wave)
        start = time.perf_counter()
        probability = stream.change_probability()
        overhead = 1000 * (time.perf_counter() - start)
        measures = {k: replay(recognizer, turn, probability, wave, k) for k in schedule}
        validate(measures)
        for trial in measures.values():
            del trial["answer"]
        measures["predicted"]["elapsed_ms"] += overhead
        results.append({"meeting": row["meeting"], "tick": row["stop"], "order": schedule,
                        "shift": probability, "shift_ms": overhead, **measures})
        if (i + 1) % 12 == 0:
            print(i + 1, len(checks), "accepted", sum(r["off"]["confirmed"] for r in results), flush=True)
    report = {
        "protocol": fingerprint(SPEC),
        "source": data.sha,
        "encoder": fingerprint(args.encoder / "ticks.onnx"),
        "readout": fingerprint(args.encoder / "readout.pt"),
        "trigger": "first annotated pause, identical audio prefix, Smart Turn at 0.5",
        "timing": "turn check through available Whisper text and word timestamps, excludes prior streaming encoder work",
        "paired_parity": True,
        "seed": SEED,
        **summarize(results),
        "trials": results,
    }
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["models"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=6)
    p.add_argument("--test", action="store_true")
    torch.set_num_threads(1)
    run(p.parse_args())
