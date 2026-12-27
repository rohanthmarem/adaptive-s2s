from __future__ import annotations

import argparse
import ctypes
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

import decode_ct2_build as build
from decode_encoder_report import LOCK, check_trace
from decode_encoder_study import FROZEN, PERIOD, benchmark, key, pcm, pilot, read
from spoken_reasoning import (
    ASR_REVISION,
    ASR_WEIGHTS,
    ROOT,
    digest,
    encode,
    sha,
    write_json,
)

HERE = Path(__file__).resolve()
DEST = ROOT / "experiments/decode/ct2/protocol.json"
RUNS = build.WORK / "profiles"
STAGES = list(build.OPERATIONS.values())
FORWARD = ["wheel", "profile", "profile", "wheel"]
ORDER = [FORWARD, ["profile", "wheel", "wheel", "profile"]]
SHAPES = [
    [512, 3000, 240],
    [512, 1500, 1536],
    [1500, 1536, 512],
    [1500, 512, 512],
    [1500, 2048, 512],
    [1500, 512, 2048],
]
MAX_CALLS = 1024
WIDTH = 7


def protocol():
    if digest(FROZEN) != LOCK:
        raise ValueError("Changed reference windows")
    inputs = [
        HERE,
        HERE.with_name("decode_ct2_report.py"),
        FROZEN.with_name("runs.jsonl"),
        build.HERE,
        build.HEADER,
        build.GUARD,
        FROZEN,
        *(
            HERE.with_name(s + ".py")
            for s in (
                "decode_encoder_study",
                "decode_encoder_report",
                "decode_whisper_study",
                "decode_whisper_pilot",
                "decode_whisper_report",
                "decode_release_guard",
                "guard_spoken_reasoning",
                "synthesis_focus_slot",
                "synthesis_focus_guard",
                "spoken_reasoning",
            )
        ),
        ROOT / "src/inkling_duplex/speech.py",
        ROOT / "src/adaptive_s2s/asr.py",
    ]
    return {
        "sources": {str(path.relative_to(ROOT)): digest(path) for path in inputs},
        "build": {
            "archives": build.ARCHIVES,
            "binaries": build.BINARY_PINS,
            "options": build.OPTIONS,
            "package": build.pinned_wheel(),
            "overlay": build.overlay(),
        },
        "model": read(FROZEN)["model"] | {"cpu_threads": 4},
        "reference": str(FROZEN.relative_to(ROOT)),
        "order_by_half": ORDER,
        "warmup_sha256": "1037d263b3a2eefecd31a5f1535008ea583856f3449df9c83be431822dbaa11c",
        "uncertainty": {"replicates": 4000, "seed": 20261227, "unit": "meeting"},
        "arms": {
            "wheel": "original_CTranslate2_4.9.4",
            "profile": "isolated_CPU_only_same_release_timed_Ruy_Mul",
        },
        "cases": "encoder_reference_in_order_30_unique_then_2_repeats_plus_warmup_each_fresh_process",
        "primary": "eligible_Ruy_Mul_wall_sum_per_unique_window_ms_both_independent_pass_medians",
        "stages": STAGES,
        "eligible_mnk": SHAPES,
        "eligible_flags": 2,
        "flags_low_to_high": [
            "transpose_a",
            "transpose_b",
            "packed_a",
            "packed_b",
            "nonunit_alpha",
            "nonzero_beta",
            "shift_compensation",
        ],
        "parity": "exact_sha256_recognition_text_and_timestamps_all_32_per_arm_per_pass_including_repeat_consistency",
        "tensor_diagnostic": "separate_contiguous_float32_encoder_sha256_across_builds_and_fresh_repeats",
        "gate": {
            "unique": 30,
            "min_eligible_median_ms_each_pass": 100,
            "exact_recognition": True,
            "within_build_tensor_repeat_exact": True,
            "max_encoder_median_drift_fraction": 0.15,
            "if_eligible": "separate_frozen_exactness_and_real_cost_experiment_required",
        },
        "guard": {
            "one_process": True,
            "one_model": True,
            "max_mib": 755,
            "pressure": 1,
            "min_start_gib": 7.2,
            "min_start_free_swap_mib": 1000,
            "stable_seconds": 10,
            "min_running_gib": 6.7,
            "min_free_swap_mib": 900,
            "no_swap_growth": True,
            "no_swapouts": True,
            "external_only": True,
            "payload_seconds": 40,
        },
        "references": [
            "https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/src/cpu/primitives.cc#L1082-L1114",
            "https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/src/cpu/backend.cc#L44-L80",
            "https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/src/layers/whisper.cc#L26-L68",
            "https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/python/tools/prepare_build_environment_macos.sh",
        ],
    }


def verify():
    if encode(read(DEST)) != encode(protocol()):
        raise ValueError("Changed study sources or registration")


def layout(index):
    if not 0 <= index < 8:
        raise ValueError("Study has eight fresh launches")
    control = read(FROZEN)
    half, position = divmod(index, 4)
    cases = [case for block in control["blocks"] for case in block["cases"]]
    return ORDER[half][position], position // 2, [control["warmup"], *cases[16 * half : 16 * (half + 1)]]


def account(records):
    inclusive, exclusive, calls = Counter(), Counter(), Counter()
    shapes = defaultdict(lambda: [0, 0])
    for kind, duration, own, m, n, k, flags in records:
        if not 0 <= kind < len(STAGES) or not 0 <= own <= duration:
            raise ValueError("Invalid stage duration")
        name = STAGES[kind]
        inclusive[name] += duration
        exclusive[name] += own
        calls[name] += 1
        if name == "Ruy":
            if own != duration or min(m, n, k) <= 0 or not 0 <= flags < 128:
                raise ValueError("Invalid Ruy signature")
            group = shapes[(m, n, k, flags)]
            group[0] += 1
            group[1] += own
    if not shapes or inclusive["WhisperEncoder"] != sum(exclusive.values()):
        raise ValueError("Missing or overlapping operation trace")
    return {
        "inclusive_ns": dict(inclusive),
        "exclusive_ns": dict(exclusive),
        "calls": dict(calls),
        "shapes": [[*shape, *times] for shape, times in sorted(shapes.items())],
    }


def capture(library, run):
    if library is None:
        return run(), None
    storage = (ctypes.c_int64 * (MAX_CALLS * WIDTH))()
    if library.decode_ct2_begin():
        raise ValueError("Nested trace")
    try:
        trace = run()
    finally:
        count = library.decode_ct2_end(storage, len(storage))
    if not 0 < count <= MAX_CALLS:
        raise ValueError("Missing or truncated trace")
    return trace, account(storage[i : i + WIDTH] for i in range(0, count * WIDTH, WIDTH))


def library_for(package):
    import ctranslate2

    if Path(ctranslate2._ext.__file__).resolve() != package / build.EXTENSION:
        raise ValueError("Unexpected CTranslate2 extension")
    lib = ctypes.CDLL(str(package / build.LIBRARY), mode=os.RTLD_LOCAL | os.RTLD_NOLOAD)
    if package == build.WHEEL:
        return None
    lib.decode_ct2_begin.argtypes = []
    lib.decode_ct2_end.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.c_size_t]
    return lib


def observe(model, recognizer, library, case):
    import numpy as np

    from inkling_duplex.speech import recognize_speech

    data = pcm(*key(case))
    if sha(data) != case["pcm16_sha256"]:
        raise ValueError("Changed waveform")
    samples = pilot.waveform(data)
    outputs = []
    original = model.encode

    def kept(*args, **kwargs):
        output = original(*args, **kwargs)
        outputs.append(output)
        return output

    with patch.object(model, "encode", kept):
        row, stages = capture(
            library, lambda: benchmark(model, lambda: recognize_speech(recognizer, samples))
        )
    tensors = []
    for output in outputs:
        array = np.asarray(output)
        if array.dtype != np.float32 or array.shape != (1, 1500, 512) or not array.flags.c_contiguous:
            raise ValueError("Unexpected encoder buffer")
        tensors.append(sha(memoryview(array).cast("B")))
    trace = {"meeting": case["meeting"], "tick": case["tick"], "tensors": tensors, "profile": stages, **row}
    validate(trace, case, library is not None)
    return trace


def validate(row, case, profiled):
    check_trace(row, case, PERIOD // 1000)
    if not row["tensors"] or not all(re.fullmatch("[a-f0-9]{64}", t) for t in row["tensors"]):
        raise ValueError("Missing tensor fingerprint")
    stages = row["profile"]
    if profiled != (stages is not None):
        raise ValueError("Unexpected profiling arm")
    if not profiled:
        return
    counts, exclusive, inclusive = (stages[k] for k in ("calls", "exclusive_ns", "inclusive_ns"))
    if not set(counts) == set(exclusive) == set(inclusive) <= set(STAGES):
        raise ValueError("Unregistered stage")
    for name in counts:
        if counts[name] <= 0 or not 0 <= exclusive[name] <= inclusive[name]:
            raise ValueError("Corrupt operation duration")
    if (
        counts["WhisperEncoder"] != len(row["tensors"])
        or inclusive["WhisperEncoder"] > row["encoder_us"] * 1000 + 500
    ):
        raise ValueError("Encoder interval outside Python call")
    if inclusive["WhisperEncoder"] != sum(exclusive.values()) or inclusive["Ruy"] != exclusive["Ruy"]:
        raise ValueError("Double counting operations")
    signatures = set()
    for m, n, k, flags, number, duration in stages["shapes"]:
        signature = m, n, k, flags
        if min(m, n, k, number) <= 0 or duration < 0 or not 0 <= flags < 128 or signature in signatures:
            raise ValueError("Corrupt shape breakdown")
        signatures.add(signature)
    if counts["Ruy"] != sum(s[4] for s in stages["shapes"]) or exclusive["Ruy"] != sum(
        s[5] for s in stages["shapes"]
    ):
        raise ValueError("Missing matrix operations")


def worker(index):
    if os.environ.get("DECODE_CT2_PARENT") != str(os.getppid()):
        raise SystemExit("Use the external CPU guard")
    verify()
    arm, repeat, cases = layout(index)
    if arm == "profile":
        sys.path.insert(0, str(build.RUNTIME))
        package = build.RUNTIME / "ctranslate2"
        manifest = read(build.RUNTIME / "manifest.json")
        if manifest["overlay"] != read(DEST)["build"]["overlay"] or manifest["flags"] != build.OPTIONS:
            raise ValueError("Build registration mismatch")
        expected = manifest["binaries"] | manifest["inputs"]
    else:
        package = build.WHEEL
        expected = build.BINARY_PINS
    if any(digest(package / path) != value for path, value in expected.items()):
        raise ValueError("Unrecognized CTranslate2 library")
    model_path = (
        Path(os.environ["DECODE_CT2_MODEL_ROOT"])
        / "models--Systran--faster-whisper-base.en/snapshots"
        / ASR_REVISION
    )
    spec = read(DEST)["model"]
    for filename in ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt"):
        target = ASR_WEIGHTS if filename == "model.bin" else spec[filename.replace(".", "_")]
        if digest(model_path / filename) != target:
            raise ValueError("Unregistered Whisper inputs")
    lib = library_for(package)
    from faster_whisper import WhisperModel

    from inkling_duplex.speech import WhisperWordRecognizer

    model = WhisperModel(
        str(model_path),
        device="cpu",
        compute_type="int8",
        cpu_threads=4,
        num_workers=1,
        local_files_only=True,
    )
    if model.model.device != "cpu" or not model.model.compute_type.startswith("int8"):
        raise ValueError("Wrong runtime")
    recognizer = WhisperWordRecognizer()
    recognizer.asr._model = model
    traces = [observe(model, recognizer, lib, case) for case in cases]
    write_json(
        RUNS / f"{index}.json",
        {
            "index": index,
            "arm": arm,
            "repeat": repeat,
            "protocol_sha256": digest(DEST),
            "binary_sha256": digest(package / build.LIBRARY),
            "compute_type": model.model.compute_type,
            "warmup": traces[0],
            "rows": traces[1:],
        },
    )


def run(index):
    verify()
    arm, _, cases = layout(index)
    result = RUNS / f"{index}.json"
    if result.exists():
        raise ValueError("Preserve earlier runs")
    tag = f"profile-{index}"
    build.guarded(tag, [sys.executable, "-B", HERE, "worker", str(index)])
    rows = read(result)["rows"]
    exact = sum(
        row["recognition_sha256"] == case["recognition_sha256"]
        for row, case in zip(rows, cases[1:], strict=True)
    )
    print(encode({"index": index, "arm": arm, "rows": len(rows), "exact": exact}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "check", "measure", "worker"))
    parser.add_argument("index", type=int, nargs="*")
    args = parser.parse_args()
    if args.action == "freeze":
        if DEST.exists():
            raise SystemExit("Registration exists")
        write_json(DEST, protocol())
    elif args.action == "measure":
        if not args.index:
            parser.error("Supply launch indices")
        for index in args.index:
            run(index)
    elif args.action == "worker":
        worker(*args.index)
    else:
        verify()
