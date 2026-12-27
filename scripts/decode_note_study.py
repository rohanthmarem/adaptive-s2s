from __future__ import annotations

import argparse
import fcntl
import os
import resource
import subprocess
import sys
import tempfile
import wave
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from unittest.mock import patch

from decode_ct2_guard import measure
from decode_whisper_study import MODEL, read
from guard_spoken_reasoning import environment
from spoken_reasoning import ASR_WEIGHTS, ROOT, digest, encode, sha, write_json
from synthesis_focus_guard import preflight
from synthesis_focus_slot import Slot

HERE = Path(__file__).resolve()
WORK = ROOT / "out/decode/note"
SPEC = ROOT / "experiments/decode/note/protocol.json"
AUDIO = ROOT / "data/conversation/ami_scenario/audio_samples/ES2003a.Mix-Headset.wav"
BUNDLE = ROOT / "out/encoder_v6/gamma232"
HEAD = ROOT / "out/encoder_v6/continuous/heads/event_head.json"
REFERENCE = ROOT / "out/encoder_v6/note_demo/ES2003a_events"
ORDERS = [(0, "ABBA"), (600, "ABBA"), (0, "BAAB")]
CASES = [(duration, arm) for duration, arms in ORDERS for arm in arms]
LIMIT = 2850
DEADLINE = 125


def transcript(text, words):
    return sha(encode([text, words]).encode())


def signatures(base):
    return {ext: digest(base.with_suffix("." + ext)) for ext in ("json", "s2n", "s2b")}


def register():
    paths = [
        HERE,
        HERE.with_name("v6_event_note.py"),
        ROOT / "src/adaptive_s2s/asr.py",
        ROOT / "src/adaptive_s2s/note_asr.py",
        ROOT / "src/adaptive_s2s/event_stream.py",
        AUDIO,
        BUNDLE / "ticks.onnx",
        BUNDLE / "readout.pt",
        HEAD,
        HEAD.with_name("small_temporal.pt"),
    ]
    files = {str(p.relative_to(ROOT)): digest(p) for p in paths}
    past = read(REFERENCE.with_suffix(".json"))
    words = [[w[k] for k in ("text", "start", "end", "prob")] for w in past["words"]]
    return {
        "sources": files,
        "arms": {"A": "WhisperASR", "B": "NoteASR"},
        "duration_zero": "complete",
        "order": CASES,
        "model": "base.en",
        "model_sha256": ASR_WEIGHTS,
        "reference": signatures(REFERENCE),
        "transcript": transcript(past["text"], words),
        "word_count": len(words),
        "controls": [
            "same_input",
            "mel_f32_sha256",
            "text_word_start_end_probability_sha256",
            "json",
            "s2n",
            "s2b",
        ],
        "decision": {"min_full_median_rss_ratio": 2, "max_median_paired_wall_delta_s": 0, "exact": True},
        "cpu_threads": 1,
        "guard": {
            "min_available_gb_exclusive": 10,
            "peak_mib_exclusive": LIMIT,
            "max_swap_growth_mib": 8,
            "pressure": 1,
            "stable_s": 10,
            "max_s": DEADLINE,
        },
    }


def prefix(path, seconds):
    if not seconds:
        return AUDIO
    with wave.open(str(AUDIO)) as source, wave.open(str(path), "wb") as output:
        output.setparams(source.getparams())
        for _ in range(seconds):
            output.writeframesraw(source.readframes(source.getframerate()))
    return path


def worker(index):
    if os.environ.get("DECODE_NOTE_PARENT") != str(os.getppid()):
        raise SystemExit("Use external guard")
    start = monotonic()
    import v6_event_note as note

    from adaptive_s2s.note_asr import BoundedMel, NoteASR

    duration, arm = CASES[index]
    peaks = {}

    def mark(stage):
        peaks[stage] = [round(monotonic() - start, 6), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss]

    mark("imports")
    row = {"index": index, "duration": duration, "arm": arm, "registration": digest(SPEC)}
    base = note.WhisperASR if arm == "A" else NoteASR

    class Measured(base):
        def transcribe(self, audio16k):
            mark("asr_start")
            from faster_whisper.feature_extractor import FeatureExtractor

            cls = FeatureExtractor if arm == "A" else BoundedMel
            original = cls.__call__

            def extract(obj, *args, **kwargs):
                mark("mel_start")
                features = original(obj, *args, **kwargs)
                mark("mel_end")
                row["mel"] = sha(memoryview(features).cast("B"))
                row["shape"] = list(features.shape)
                mark("hash_end")
                return features

            with patch.object(cls, "__call__", extract):
                result = super().transcribe(audio16k)
            mark("asr_end")
            row["word_count"] = len(result.words)
            row["transcript"] = transcript(
                result.text, [[w.text, w.start, w.end, w.prob] for w in result.words]
            )
            return result

    with tempfile.TemporaryDirectory(dir=WORK) as directory:
        temp = Path(directory)
        out = temp / "events"
        clip = prefix(temp / "prefix.wav", duration)
        argv = [
            "v6_event_note",
            str(clip),
            "--out",
            str(out),
            "--encoder",
            str(BUNDLE),
            "--event-head",
            str(HEAD),
        ]
        with patch.object(note, "WhisperASR", Measured), patch.object(sys, "argv", argv):
            mark("start")
            note.main()
            mark("finish")
        row["files"] = signatures(out)
        row["stages"] = peaks
        write_json(WORK / f"worker-{index}.json", row)


def ready(slot):
    _, available = preflight(10)
    if available <= 10 or slot.sample().pressure != 1:
        raise SystemExit("Insufficient initial headroom")
    first = slot.sample()
    with subprocess.Popen(
        ["vm_stat", "-c", "14", "1"], stdout=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True
    ) as events:
        try:
            for line in events.stdout:
                if not line.strip() or not line.lstrip()[0].isdigit():
                    continue
                state = slot.sample()
                if state.pressure != 1 or state.used > first.used or state.free < 900:
                    raise SystemExit("Unstable preflight")
                if state.time - first.time >= 10:
                    _, available = preflight(10)
                    if available > 10 and slot.sample().pressure == 1:
                        return state, available
                    break
        finally:
            if events.poll() is None:
                events.terminate()
    raise SystemExit("No stable CPU slot")


def run(index):
    spec = read(SPEC)
    if not 0 <= index < len(CASES) or spec["order"][index] != list(CASES[index]):
        raise ValueError("Unknown arm")
    dest = WORK / f"run-{index}.json"
    if dest.exists() or (WORK / f"worker-{index}.json").exists():
        raise ValueError("Preserve previous attempts")
    for filename, expected in spec["sources"].items():
        if digest(ROOT / filename) != expected:
            raise ValueError(f"Changed input {filename}")
    earliest, latest = [datetime.fromisoformat(os.environ["DECODE_NOTE_" + k]) for k in ("FROM", "UNTIL")]
    if not earliest <= datetime.now(UTC) < latest:
        raise SystemExit("Outside agreed CPU window")
    slot = Slot()
    state, gb = ready(slot)
    if (latest - datetime.now(UTC)).total_seconds() < DEADLINE + 2:
        raise SystemExit("Insufficient slot remaining")
    if digest(MODEL / "model.bin") != ASR_WEIGHTS:
        raise ValueError("Model changed")
    env = environment() | {
        "DECODE_NOTE_PARENT": str(os.getpid()),
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": "out/e2v_study/lib:src:scripts:out/encoder_v6/lib",
    }
    low = state.used
    start = monotonic()
    stats = {"index": index, "start": datetime.now(UTC).isoformat(), "gb": gb}
    peak = growth = 0
    reason = None
    child = subprocess.Popen(
        [sys.executable, "-B", "-u", HERE, "worker", str(index)], cwd=ROOT, stdin=subprocess.DEVNULL, env=env
    )
    try:
        while True:
            try:
                child.wait(timeout=0.045)
            except subprocess.TimeoutExpired:
                try:
                    peak = max(peak, measure(child.pid))
                except OSError:
                    child.wait(timeout=1)
            state = slot.sample()
            low = min(low, state.used)
            growth = max(growth, state.used - low)
            if state.pressure != 1 or growth > 8 or slot.check(state.free):
                reason = "memory_pressure"
            if peak >= LIMIT - 32 or monotonic() - start >= DEADLINE:
                reason = "rss_or_time"
            if reason or child.returncode is not None:
                break
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=2)
        stats.update(
            elapsed_s=round(monotonic() - start, 5),
            sampled_peak_mib=round(peak, 3),
            swap_growth_mib=growth,
            returncode=child.returncode,
            stop=reason,
            min_free_swap_mib=slot.minimum_swap_mib,
        )
        with (WORK / "guard.jsonl").open("a") as output:
            print(encode(stats), file=output)
    if reason or child.returncode:
        raise SystemExit(encode(stats))
    row = read(WORK / f"worker-{index}.json")
    if row["stages"]["finish"][1] >= LIMIT * 2**20:
        raise SystemExit("Peak RSS above cap")
    write_json(dest, row | {"guard": stats})
    print(
        encode(
            {
                "index": index,
                "time": stats["elapsed_s"],
                "peak": row["stages"]["finish"][1] / 2**20,
                "mel": row["mel"],
                "words": row["word_count"],
                "archive": row["files"] == spec["reference"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["freeze", "run", "worker"])
    parser.add_argument("indices", type=int, nargs="*")
    args = parser.parse_args()
    if args.action == "worker":
        worker(*args.indices)
    elif args.action == "freeze":
        if SPEC.exists():
            raise ValueError("Frozen study exists")
        write_json(SPEC, register())
    else:
        os.setpriority(os.PRIO_PROCESS, 0, 19)
        WORK.mkdir(parents=True, exist_ok=True)
        with (WORK / "guard.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for index in args.indices:
                run(index)
