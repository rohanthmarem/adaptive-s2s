from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from threading import Timer
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from inkling_duplex.speech import KokoroOnnxVoice, OUTPUT_RATE

PHRASES = (
    "The library closes at five on Sundays, so you have about two hours left to return the books.",
    "I'll move the review to Friday afternoon and send the updated invitation to everyone who joined the design "
    "meeting last week, including the developers who are testing the new version and the people who are writing "
    "the release notes.",
)
DELAYS_MS = (10, 25, 50, 100, 150, 200, 170, 90, 40, 15, 60, 140)
SWEEP_MS = (
    (30, 65, 75, 90, 100, 110, 125, 150, 185, 220, 300, 440, 500, 650, 780, 850),
    (90, 140, 175, 195, 220, 240, 270, 310, 350, 390, 455, 550, 650, 750, 930, 1100, 1250, 1430, 1610, 1890),
)


def interrupt(voice, text, delay_ms):
    session = voice.tts._load().sess
    run = session.run
    times = []

    def stop():
        times.append(perf_counter())
        voice.cancel()
        times.append(perf_counter())

    def run_with_timer(*args, **kwargs):
        timer = Timer(delay_ms / 1000, stop)
        timer.start()
        try:
            return run(*args, **kwargs)
        finally:
            timer.cancel()
            timer.join()

    if delay_ms is not None:
        session.run = run_with_timer
    start = perf_counter()
    try:
        samples = voice.synthesize(text, style=SimpleNamespace(speed=0.94))
    finally:
        session.run = run
    end = perf_counter()
    if delay_ms is not None and (len(times) != 2 or len(samples)):
        raise RuntimeError(f"Expected one interrupted render after {delay_ms} ms, got {len(samples)} samples")
    if delay_ms is None and (not len(samples) or not np.isfinite(samples).all() or not np.any(samples)):
        raise RuntimeError("Missing reference or recovery audio")
    return samples, dict(
        delay_s=delay_ms / 1000 if delay_ms is not None else None,
        wall_ms=round(1000 * (end - start), 3), samples=len(samples),
        caller_ms=round(1000 * (times[1] - times[0]), 3) if times else None,
        cancel_to_idle_ms=round(1000 * (end - times[0]), 3) if times else None,
        sha256=hashlib.sha256(samples.tobytes()).hexdigest() if len(samples) else None,
    )


def benchmark(voices, delays, output):
    rows = []
    arms = list(voices)
    for case, (text, offsets) in enumerate(zip(PHRASES, delays, strict=True)):
        reference = None
        for index, delay in enumerate((None, *offsets, None)):
            shift = (case + index) % len(arms)
            for arm in arms[shift:] + arms[:shift]:
                samples, result = interrupt(voices[arm], text, delay)
                if delay is None:
                    if reference is not None:
                        np.testing.assert_array_equal(reference, samples)
                    reference = samples.copy()
                    sf.write(output / f"reference-{arm}-{case}-{index}.wav", samples, OUTPUT_RATE, subtype="FLOAT")
                rows.append(dict(arm=arm, case=case, **result))
        for arm in arms:
            elapsed = [
                r["cancel_to_idle_ms"] for r in rows
                if r["arm"] == arm and r["case"] == case and r["delay_s"] is not None
            ]
            print(arm, case, "worker idle ms at p50, p95, max", np.percentile(elapsed, [50, 95, 100]).round(3))
    (output / "timings.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Interrupt Kokoro at fixed offsets from ONNX inference and verify recovery")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpu-bundle", type=Path, help="Use the compiled graph in this directory")
    parser.add_argument("--control-bundle", type=Path, help="Interleave a previous bundle and require bit-identical PCM")
    parser.add_argument("--phase-sweep", action="store_true", help="Also interrupt later operators in long renders")
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("positive thread count required")
    os.environ["ONNX_PROVIDER"] = "CPUExecutionProvider"
    voices = {}
    if args.control_bundle:
        voices["control"] = KokoroOnnxVoice(cpu_bundle=args.control_bundle, cpu_threads=args.threads)
    voices["candidate"] = KokoroOnnxVoice(cpu_bundle=args.cpu_bundle or "", cpu_threads=args.threads)
    for voice in voices.values():
        voice.warm()
    args.out.mkdir(parents=True, exist_ok=True)
    benchmark(voices, SWEEP_MS if args.phase_sweep else [DELAYS_MS] * len(PHRASES), args.out)


if __name__ == "__main__":
    main()
