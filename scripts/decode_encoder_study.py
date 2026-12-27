from __future__ import annotations

import argparse
import os
import resource
from contextlib import ExitStack
from pathlib import Path
from threading import Event, Thread
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

import decode_release_guard as guard
import decode_whisper_pilot as pilot
from decode_whisper_confirm import FIRST, LOCK, key
from decode_whisper_report import OUTPUT
from decode_whisper_study import DEST, MODEL, ROOT, pcm, read
from spoken_reasoning import ASR_WEIGHTS, digest, encode, sha, write_json

HERE = Path(__file__).resolve()
FROZEN = ROOT / "experiments/decode/encoder/protocol.json"
RAW = ROOT / "out/decode/encoder"
ORDERS = ((1, 2, 4), (4, 2, 1), (2, 4, 1), (1, 4, 2), (4, 1, 2), (2, 1, 4), (1, 2, 4), (4, 2, 1))
PERIOD = 32_000_000
VARIABLE = "DECODE_ENCODER_RUN"


def plan():
    base, recorded = read(DEST), read(OUTPUT)
    if digest(OUTPUT) != "d4a9ae7960ba7d19d4bfb2f3a5ba693845c5a728e86115f5bef00146a1fae511":
        raise ValueError("Unverified recognition references")
    clips = base["evidence"]["pilot"][1:]
    batches = read(LOCK)["batches"]
    clips += [clip for group in batches for clip in group[1:]]
    refs = read(FIRST)["rows"] + [r for packet in recorded["batches"] for r in packet["rows"]]
    cases = []
    for i, (clip, ref) in enumerate(zip(clips, refs, strict=True)):
        name, tick = key(clip)
        if key(clip) != key(ref) or sha(pcm(name, tick)) != clip["pcm16_sha256"]:
            raise ValueError("Mismatched audio or recognition reference")
        cases.append(
            {
                "meeting": name,
                "tick": tick,
                "pcm16_sha256": clip["pcm16_sha256"],
                "repeat": i >= 30,
                "recognition_sha256": ref["recognition_sha256"],
            }
        )
    if len(set(map(key, cases[:30]))) != 30 or len(cases) != 32:
        raise ValueError("Expected the published 30 development windows and 2 repeats")
    return {
        "sources": {
            str(p.relative_to(ROOT)): digest(p) for p in (HERE, DEST, FIRST, LOCK, OUTPUT, pilot.PILOT)
        },
        "model": {k: v for k, v in base["whisper"].items() if k != "cpu_threads"},
        "reference_threads": 1,
        "candidate_threads": [2, 4],
        "threading": "one_cpu_worker_explicit_ctranslate2_intra_threads_other_thread_limits_one",
        "warmup": batches[0][0],
        "blocks": [
            {"order": list(order), "cases": cases[4 * i : 4 * i + 4]} for i, order in enumerate(ORDERS)
        ],
        "primary": "paired_median_asr_wall_ms_same_final_audio_to_text_and_timestamps",
        "secondary": [
            "encoder_wall_ms",
            "search_wall_ms",
            "alignment_wall_ms",
            "cpu_ms",
            "deadline_lateness_us",
        ],
        "uncertainty": {
            "paired_median_bootstrap": ["meeting", "block"],
            "replicates": 4000,
            "seed": 20261227,
        },
        "observations": {
            "performance": "30_unique_accepted_pauses_including_slow_and_changed_outputs",
            "parity": "30_unique_plus_two_repeats_word_text_start_end_sha256",
            "timer": "all_32ms_deadlines_within_unique_asr_intervals_end_censored",
            "cpu_ratio": "sum_process_time_over_30_unique_divided_by_reference",
        },
        "timer_period_ns": PERIOD,
        "preview_requests": 0,
        "future_samples": 0,
        "all_work": "include_all_passes_and_mismatches_no_rerolls_warmup_reported_separately",
        "gate": {
            "complete_blocks": 8,
            "unique_windows": 30,
            "exact_reference_and_repeat_hashes": True,
            "min_median_gain_ms": 100,
            "max_marginal_asr_p95_regression_ms": 0,
            "max_mean_cpu_ratio": 1.30,
            "max_timer_p95_increase_us": 2000,
            "max_additional_full_period_misses": 0,
            "choice": "fewest_passing_threads",
        },
        "guard": "unchanged_decode_whisper_pilot_run_755MiB_one_model_per_process",
        "references": [
            "https://opennmt.net/CTranslate2/parallel.html",
            "https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/src/utils.cc#L72-L90",
            "https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/src/cpu/backend.cc#L44-L80",
            "https://github.com/SYSTRAN/faster-whisper/blob/v1.2.1/faster_whisper/transcribe.py",
        ],
    }


def timer_row(wakes, start, end):
    count = (end - start) // PERIOD
    return [
        max(0, round(((min(wakes[i], end) if i < len(wakes) else end) - start - (i + 1) * PERIOD) / 1000))
        for i in range(count)
    ]


def benchmark(model, recognize):
    timings = {"encoder": [], "search": [], "alignment": []}
    wakes = []
    launched, synced, done = Event(), Event(), Event()

    def tick():
        synced.set()
        launched.wait()
        while not done.wait(max(0, (start + (len(wakes) + 1) * PERIOD - perf_counter_ns()) * 1e-9)):
            wakes.append(perf_counter_ns())

    def instrument(method, stage):
        def measured(*args, **kwargs):
            t0 = perf_counter_ns()
            result = method(*args, **kwargs)
            timings[stage].append(perf_counter_ns() - t0)
            return result

        return measured

    with ExitStack() as stack:
        for name, stage in (
            ("encode", "encoder"),
            ("generate_with_fallback", "search"),
            ("add_word_timestamps", "alignment"),
        ):
            stack.enter_context(patch.object(model, name, instrument(getattr(model, name), stage)))
        sentinel = Thread(target=tick, daemon=True)
        sentinel.start()
        if not synced.wait(1):
            start = perf_counter_ns()
            done.set()
            launched.set()
            sentinel.join(1)
            raise RuntimeError("Scheduling timer did not start")
        cpu, start = process_time_ns(), perf_counter_ns()
        launched.set()
        try:
            result = recognize()
            end, spent = perf_counter_ns(), process_time_ns() - cpu
        finally:
            done.set()
            sentinel.join(1)
    if sentinel.is_alive() or not timings["encoder"] or not timings["search"]:
        raise RuntimeError("Missing scheduling or inference trace")
    return {
        "recognition_sha256": sha(encode([result.text, result.words]).encode()),
        "word_count": len(result.words),
        "passes": len(timings["search"]),
        "wall_us": round((end - start) / 1000),
        "cpu_us": round(spent / 1000),
        "lateness_us": timer_row(wakes, start, end),
        **{f"{stage}_us": round(sum(values) / 1000) for stage, values in timings.items()},
    }


def prepare(index):
    protocol = read(FROZEN)
    if not 0 <= index < 24 or protocol["sources"][str(HERE.relative_to(ROOT))] != digest(HERE):
        raise ValueError("Unregistered encoder runner")
    block = protocol["blocks"][index // 3]
    return protocol, block, block["order"][index % 3]


def worker(index):
    if os.environ.get("WHISPER_PROBE_PARENT") != str(os.getppid()):
        raise SystemExit("Use the supervised encoder study")
    spec, block, threads = prepare(index)
    if digest(MODEL / "model.bin") != ASR_WEIGHTS:
        raise ValueError("Changed model")
    from faster_whisper import WhisperModel

    from inkling_duplex.speech import WhisperWordRecognizer, recognize_speech

    recognizer = WhisperWordRecognizer()
    model = WhisperModel(
        str(MODEL),
        device="cpu",
        compute_type="int8",
        cpu_threads=threads,
        num_workers=1,
        local_files_only=True,
    )
    recognizer.asr._model = model
    if model.model.device != "cpu":
        raise RuntimeError("Expected CPU")
    rows = []
    for clip in [spec["warmup"], *block["cases"]]:
        data = pcm(*key(clip))
        if sha(data) != clip["pcm16_sha256"]:
            raise ValueError("Changed input")
        samples = pilot.waveform(data)
        trace = benchmark(model, lambda samples=samples: recognize_speech(recognizer, samples))
        rows.append({"meeting": clip["meeting"], "tick": clip["tick"], **trace})
    print(
        encode(
            {
                "index": index,
                "protocol_sha256": digest(FROZEN),
                "threads": threads,
                "compute_type": model.model.compute_type,
                "warmup": rows[0],
                "rows": rows[1:],
            }
        )
    )


def run(index):
    prepare(index)
    os.environ[VARIABLE] = str(index)
    pilot.DEST = FROZEN
    pilot.PILOT = HERE
    pilot.RESULT = RAW / f"run-{index:02d}.json"
    pilot.run()


def verify(freeze):
    spec = plan()
    if freeze and not FROZEN.exists():
        write_json(FROZEN, spec)
    if read(FROZEN) != spec:
        raise ValueError("Changed encoder study")
    print(encode({"protocol": digest(FROZEN), "blocks": len(spec["blocks"])}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "verify", "worker", "measure", "preflight"))
    parser.add_argument("--run", type=int, choices=range(24))
    args = parser.parse_args()
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    if args.action == "worker":
        worker(int(os.environ[VARIABLE]))
    elif args.action == "measure":
        if args.run is None:
            parser.error("One registered run is required")
        run(args.run)
    elif args.action == "preflight":
        print(encode(pilot.readiness(pilot.Slot())))
    else:
        guard.CAP_MIB = 96
        resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
        guard.run(lambda: verify(args.action == "freeze"))
