import argparse
import fcntl
import hashlib
import io
import json
import os
import resource
import signal
import subprocess
import sys
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic

from policy_reply_pilot import (
    FRAMES, LOCK, MANIFEST, OBSERVED, PROTOCOL, ROOT, WORK, read, runtime, save, sha, source_hash, stamp,
)
from policy_reply_pilot.index import bind, materialize, payload

PARENT = "REPLY_PILOT_PARENT"
MODULE = "policy_reply_pilot.capture"
LIMITS = {
    "device": "cpu", "max_mib": 2048, "pressure_max": 2, "available_gib": 8.5, "swap_free_mib": 800,
    "swap_growth_mib": 0, "stable_s": 10, "nice": 19,
}


def implementation():
    folder = Path(__file__).resolve().parent
    files = [
        PROTOCOL, *[folder / (n + ".py") for n in ("__init__", "index", "capture")],
        *(ROOT / "scripts" / (n + ".py") for n in (
            "maptask_download", "maptask_eval", "policy_spoken_capture", "decode_live_asr_study",
            "guard_spoken_reasoning", "decode_note_process_study", "synthesis_focus_slot",
        )),
        *(ROOT / "src/inkling_duplex" / (n + ".py") for n in ("engine", "speech", "policy_check")),
        *(ROOT / "src/adaptive_s2s" / (n + ".py") for n in (
            "causal_prosody", "affect_runtime", "asr", "affect_onnx", "event_stream", "focus_cue", "word_focus",
        )),
    ]
    return {str(p.relative_to(ROOT)): sha(p) for p in files}


def freeze():
    runtime()
    pairs, items, summary = bind()
    materialize(items)
    controls = {
        "source": implementation(), "limits": LIMITS, "manifest": sha(MANIFEST),
        "ordered_pairs": stamp([(a["id"], b["id"]) for a, b in pairs]),
        "feature_blocks": stamp([sha(p) for p in sorted(FRAMES.glob("*.npz"))]),
        "qwen_audit": summary, "recordings": len(items),
    }
    save(LOCK, controls)
    print("bound", len(pairs), "training pairs", len(items), "recordings", sha(LOCK))


def inputs():
    lock = read(LOCK)
    if lock["source"] != implementation() or lock["limits"] != LIMITS:
        raise ValueError("Changed capture implementation")
    source_hash(MANIFEST, lock["manifest"])
    items = [json.loads(line) for line in MANIFEST.read_bytes().splitlines()]
    if not len(items) == lock["recordings"] == len({r["id"] for r in items}) == 340:
        raise ValueError("Unexpected acoustic panel")
    return items


def observations(items, *, partial=False):
    records = []
    if OBSERVED.exists():
        records = [json.loads(line) for line in OBSERVED.read_bytes().splitlines()]
    if len(records) > len(items) or not partial and len(records) != len(items):
        raise ValueError("Incomplete or excessive training observations")
    signature = sha(LOCK)
    for r, item in zip(records, items):
        if r["id"] != item["id"] or r["source"] != item["sha256"] or r["lock"] != signature:
            raise ValueError("Misassigned acoustic observation")
    return records


def describe(analysis, samples, text, words):
    from inkling_duplex.engine import preview_prosody

    settings, _, analyzer = analysis
    if not text:
        return {"cue": "", "evidence": "absent"}
    analyzer.reset()
    stream = settings.affect_stream(analyzer.affect)
    tick = stream.tick_samples
    for end in range(tick, len(samples) + 1, tick):
        stream.push(samples[end - tick:end])
    stream = stream.complete(samples)
    observation, _ = preview_prosody(analyzer, samples, text, words, affect_stream=stream)
    return {
        "cue": settings.delivery(observation, stream, len(samples)),
        "evidence": observation.spans[-1].evidence if observation.spans else "missing",
    }


def observe(analysis, item):
    import numpy as np
    import soundfile as sf
    from inkling_duplex.speech import INPUT_RATE, recognize_speech, to_rate

    settings, recognizer, _ = analysis
    speech, rate = sf.read(io.BytesIO(payload(item)), dtype="float32")
    if rate != 20000 or len(speech) != item["frames"] or speech.ndim != 1 or not np.isfinite(speech).all():
        raise ValueError("Malformed public training clip")
    samples = to_rate(speech, rate, INPUT_RATE)
    decoded = recognize_speech(recognizer, samples, numeric_spacing=settings.asr_numeric_spacing)
    actual = describe(analysis, samples, decoded.text, list(decoded.words))
    canonical = item["reference"]
    intervals = [
        (w, a / rate, b / rate) for w, (a, b) in zip(canonical.split(), item["word_spans"], strict=True)
    ]
    reference = describe(analysis, samples, canonical, intervals)
    return {
        "id": item["id"], "source": item["sha256"], "resampled": hashlib.sha256(samples.tobytes()).hexdigest(),
        "lock": sha(LOCK), "heard": decoded.text, "actual": actual, "reference": reference,
    }


def worker():
    from decode_live_asr_study import THREAD_LIMITS, slot_end
    from policy_spoken_capture import build, verify_assets

    slot_end()
    if os.environ.get(PARENT) != str(os.getppid()) or os.getpgrp() != os.getpid():
        raise SystemExit("Run capture under the CPU supervisor")
    if any(os.getenv(k) != "1" for k in THREAD_LIMITS) or os.environ.get("ONNX_PROVIDER") != "CPUExecutionProvider":
        raise SystemExit("Invalid serial CPU settings")
    os.nice(max(0, LIMITS["nice"] - os.getpriority(os.PRIO_PROCESS, 0)))
    items = inputs()
    offset = len(observations(items, partial=True))
    config = runtime()
    verify_assets(config)
    analysis = build(config)
    start = monotonic()
    with OBSERVED.open("a") as stream:
        for i, item in enumerate(items[offset:], offset + 1):
            record = observe(analysis, item)
            stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            if i % 40 == 0 or i in (offset + 5, len(items)):
                elapsed = monotonic() - start
                eta = elapsed * (len(items) - i) / (i - offset)
                print("train", i, len(items), "elapsed", round(elapsed, 1), "remaining", round(eta, 1), flush=True)


def monitor(guard):
    from decode_live_asr_study import Tree, environment

    env = environment() | {
        PARENT: str(os.getpid()), "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": "src:scripts:.",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    tree = Tree()
    reason = None
    start = datetime.now(UTC)
    process = subprocess.Popen(
        [sys.executable, "-B", "-u", "-m", MODULE, "worker"],
        cwd=ROOT, stdin=subprocess.DEVNULL, start_new_session=True, env=env,
    )
    peak = 0
    try:
        while True:
            try:
                process.wait(timeout=0.04)
            except subprocess.TimeoutExpired:
                try:
                    tree.update(process.pid)
                except OSError:
                    if process.poll() is None:
                        raise
            peak = max(peak, tree.bound + resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            reason = guard.observe(peak)
            if reason or process.returncode is not None:
                break
    finally:
        if process.poll() is None or process.returncode:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=3)
    record = {
        "started": start.isoformat(), "seconds": round((datetime.now(UTC) - start).total_seconds(), 3),
        "status": process.returncode, "stop": reason, "peak_combined_mib": round(peak / 2**20, 2),
        "available_gib": guard.slot.minimum_gb, "free_swap_mib": guard.slot.minimum_swap_mib,
        "pressure": guard.max_level, "growth_mib": guard.growth, "source": sha(LOCK),
        "observed": sha(OBSERVED) if OBSERVED.exists() else None,
    }
    save(WORK / ("run-" + start.strftime("%Y%m%d-%H%M%S") + ".json"), record)
    print(json.dumps(record), flush=True)
    if process.returncode or reason:
        raise SystemExit("Acoustic work stopped, preserve completed rows")


def supervised():
    from decode_live_asr_study import Guard, LIMITS as current

    if current != LIMITS:
        raise ValueError("Changed CPU guard")
    guard = Guard()
    items = inputs()
    with (WORK / "serial.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if len(observations(items, partial=True)) < len(items):
            guard.start()
            monitor(guard)
        print("captured", len(observations(items)), sha(OBSERVED))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze", "preflight", "capture", "worker"))
    parser.add_argument("--start")
    parser.add_argument("--end")
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    elif args.stage == "preflight":
        print("bound public training clips", len(inputs()), "encoder", runtime()["encoding"])
    elif args.stage == "worker":
        worker()
    else:
        if not args.start or not args.end:
            parser.error("Pass the approved UTC window via --start and --end")
        os.environ.update(DECODE_LIVE_ASR_FROM=args.start, DECODE_LIVE_ASR_UNTIL=args.end)
        supervised()


if __name__ == "__main__":
    main()
