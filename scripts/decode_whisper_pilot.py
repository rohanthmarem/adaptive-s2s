from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
from tempfile import TemporaryFile
from time import monotonic

from decode_release_guard import competing
from decode_whisper_probe import milliseconds, profile, summarize
from decode_whisper_study import (
    DEST,
    MODEL,
    PILOT,
    ROOT,
    SAMPLES,
    pcm,
    prompt_timings,
    read,
    verify,
)
from guard_spoken_reasoning import environment, pressure, usage
from spoken_reasoning import digest, encode, sha, write_json
from synthesis_focus_slot import Slot

RESULT = ROOT / "out/decode/whisper/pilot.json"


def compare(model, recognize, order):
    if order not in ("AB", "BA"):
        raise ValueError("A reference and a probe are both required")
    for arm in order:
        if arm == "A":
            start = milliseconds()
            original = recognize()
            baseline_ms = milliseconds() - start
        else:
            measured, trace = profile(model, recognize)
    if original != measured:
        raise ValueError("Timing changed the accepted transcript or word timestamps")
    return {
        "baseline_ms": baseline_ms,
        **trace,
        "word_count": len(original.words),
        "recognition_sha256": sha(encode([original.text, original.words]).encode()),
    }


def waveform(data):
    import numpy as np

    audio = np.frombuffer(data, dtype="<i2").astype(np.float32) / np.float32(32768)
    return audio if len(audio) == SAMPLES else audio.reshape(SAMPLES, 2).mean(axis=1, dtype=np.float32)


def worker():
    if os.environ.get("WHISPER_PROBE_PARENT") != str(os.getppid()):
        raise SystemExit("Use the supervised pilot")
    from benchmark_spoken_reasoning import recognition

    from inkling_duplex.speech import WhisperWordRecognizer, recognize_speech

    recognizer = WhisperWordRecognizer()
    recognizer.asr = recognition()
    rows = []
    for clip in read(DEST)["evidence"]["pilot"]:
        data = pcm(clip["meeting"], clip["tick"])
        if sha(data) != clip["pcm16_sha256"]:
            raise ValueError("Changed AMI waveform")
        wave = waveform(data)
        if clip["order"] == "warm":
            recognize_speech(recognizer, wave)
            continue
        result = compare(
            recognizer.asr._model, lambda wave=wave: recognize_speech(recognizer, wave), clip["order"]
        )
        rows.append({"meeting": clip["meeting"], "tick": clip["tick"], "order": clip["order"], **result})
    print(
        encode({"protocol_sha256": digest(DEST), "rows": rows, "summary": summarize(rows, prompt_timings())})
    )


def readiness(slot):
    state = slot.sample()
    return {
        "available_gib": round(state.available, 3),
        "free_swap_mib": round(state.free, 3),
        "pressure": state.pressure,
        "eligible_for_stability_check": state.safe() and state.pressure == 1 and not competing(),
    }


def run():
    if RESULT.exists():
        raise SystemExit("Pilot already recorded")
    slot = Slot()
    if not readiness(slot)["eligible_for_stability_check"]:
        raise SystemExit("Insufficient CPU headroom")
    verify()
    low, available, cap = slot.start()
    if pressure() != 1 or competing():
        raise SystemExit("CPU window changed")
    args = [sys.executable, "-B", str(PILOT), "worker"]
    env = environment() | {
        "WHISPER_PROBE_PARENT": str(os.getpid()),
        "CUDA_VISIBLE_DEVICES": "",
        "HF_HUB_CACHE": str(MODEL.parents[2]),
    }
    start = monotonic()
    peak = growth = 0
    with TemporaryFile() as output:
        child = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=output, cwd=ROOT, env=env)
        try:
            while True:
                try:
                    child.wait(timeout=0.08)
                except subprocess.TimeoutExpired:
                    try:
                        info = usage(child.pid)
                    except OSError:
                        if child.poll() is None:
                            raise
                    else:
                        peak = max(peak, info.physical_bytes, info.peak_physical_bytes, info.resident_bytes)
                state = slot.sample()
                low = min(low, state.used)
                growth = max(growth, state.used - low)
                if state.pressure != 1 or growth or slot.check(state.free) or peak >= cap * 2**20:
                    raise SystemExit("Whisper pilot stopped for memory pressure")
                if monotonic() - start >= 40:
                    raise SystemExit("Whisper pilot timed out")
                if child.returncode is not None:
                    break
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)
        peak = max(peak, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        if child.returncode or peak >= cap * 2**20:
            raise SystemExit("Whisper pilot failed or exceeded its memory limit")
        output.seek(0)
        result = json.load(output)
    if result["protocol_sha256"] != digest(DEST) or len(result["rows"]) != 4:
        raise ValueError("Unmatched pilot")
    result["resources"] = {
        "peak_mib": round(peak / 2**20, 2),
        "initial_gib": round(available, 3),
        "elapsed_s": round(monotonic() - start, 3),
        "swap_growth_mib": growth,
    }
    write_json(RESULT, result)
    print(encode(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("preflight", "measure", "worker"))
    action = parser.parse_args().action
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    if action == "worker":
        worker()
    elif action == "preflight":
        print(encode(readiness(Slot())))
    else:
        run()
