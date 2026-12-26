from __future__ import annotations

import argparse
import math
import os
import platform
import re
import subprocess
from collections import Counter
from dataclasses import fields
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import monotonic

from benchmark_decode import PilotExample, committed_prefix
from build_decode_native import HEADERS, LIBRARIES, NATIVE, file_sha256
from decode_opening_clock import Change, shift
from decode_opening_data import DEST, LOCK, lines, load, read
from decode_opening_draft import remap_blocks
from decode_opening_freeze import protocol
from decode_opening_report import REGISTRATION_SHA
from inkling_decode import (
    ADAPTER,
    ARTIFACTS,
    Q2,
    Q2_SHA256,
    RELEASE,
    ROOT,
    SERVER,
    check_sample,
    memory_sample,
    monitor_memory,
)
from local_gpu import local_server
from spoken_reasoning import digest, write_json
from synthesis_schedule import key

BINARY = NATIVE / "inkling-opening"
FROZEN = DEST / "smoke.json"
OUTPUT = ARTIFACTS / "opening-smoke"
SCRIPTS = ROOT / "scripts"
FLAGS = ["clang++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror"]
MODES = ("plain", "armed", "comma", "early", "reject0", "reject1", "reject2", "reject3")
FULL, PARTIAL, MISS, NONE = "t37_neutral", "t39_neutral", "t39_happy", "h03_firm"
CONTROLS = [FULL, PARTIAL, MISS, NONE]
CASES = [
    (NONE, "plain", True),
    *((case, "plain", False) for case in CONTROLS),
    (MISS, "comma", True),
    (FULL, "reject0", False),
    (NONE, "armed", False),
    (FULL, "comma", False),
    (PARTIAL, "early", False),
    (FULL, "reject3", False),
    (MISS, "early", False),
    (PARTIAL, "armed", False),
    (FULL, "reject1", False),
    (MISS, "armed", False),
    (FULL, "early", False),
    (PARTIAL, "comma", False),
    (FULL, "reject2", False),
    (FULL, "armed", False),
    (NONE, "early", False),
    (NONE, "plain", True),
    *((case, "plain", False) for case in reversed(CONTROLS)),
]
SOURCES = [
    "decode_opening_native.cpp",
    "decode_opening_verified.hpp",
    "decode_opening_fixture.cpp",
    "decode_opening_smoke.py",
    "decode_opening_smoke_checks.py",
    "decode_opening_report.py",
    "decode_opening_freeze.py",
    "decode_native_gate.hpp",
    "build_decode_native.py",
    "benchmark_decode.py",
    "inkling_decode.py",
    "local_gpu.py",
    "pilot_dataset.py",
    "synthesis_schedule.py",
    "spoken_reasoning.py",
]
PRIOR = [LOCK, DEST / "results.json", DEST / "rows.jsonl", DEST.parent / "native/protocol.json"]
TIME_LIMIT = 180
MIN_FREE = 62
MIN_GIB = 10.5
ADAPTER_SHA = "725dde8018749f4e5764378519d1e84a9b4d0eafee17ef12b66a730f3508c1d4"


def compile_target():
    if (platform.system(), platform.machine(), RELEASE) != ("Darwin", "arm64", "b13718"):
        raise ValueError("Apple Silicon b13718 required")
    lib = SERVER.parent
    for name, expected in LIBRARIES.items():
        runtime = lib / f"lib{name}.1.dylib"
        if not (lib / f"lib{name}.dylib").samefile(runtime) or file_sha256(runtime) != expected:
            raise ValueError("Unrecognized decoder library")
    include = NATIVE / "include"
    if any(file_sha256(include / name) != expected for name, expected in HEADERS.items()):
        raise ValueError("Unrecognized decoder headers")
    with TemporaryDirectory(dir=NATIVE) as folder:
        tmp = Path(folder)
        fixture = tmp / "simulate"
        command = [
            *FLAGS,
            "-isystem",
            include,
            SCRIPTS / "decode_opening_native.cpp",
            "-L",
            lib,
            f"-Wl,-rpath,@executable_path/../{lib.name}",
            "-lllama",
            "-lggml",
            "-lggml-base",
            "-lggml-cpu",
            "-o",
            tmp / BINARY.name,
        ]
        for args in ([*FLAGS, SCRIPTS / "decode_opening_fixture.cpp", "-o", fixture], [fixture], command):
            subprocess.run(args, check=True, stdin=subprocess.DEVNULL, timeout=45)
        (tmp / BINARY.name).replace(BINARY)
    return file_sha256(BINARY)


def expected(pieces, mode, specs):
    if mode in ("plain", "armed"):
        return 0, 0
    spec = specs["early" if mode.startswith("reject") else mode]
    trigger, draft = spec["after"], spec["draft"].copy()
    if pieces[: len(trigger)] != trigger:
        return 0, 0
    if mode.startswith("reject"):
        draft[int(mode[-1])] = trigger[0]
    count = 0
    for guess, actual in zip(draft, pieces[len(trigger) :]):
        if guess != actual:
            break
        count += 1
    return len(draft), count


def plan():
    original = read(LOCK)
    if digest(LOCK) != REGISTRATION_SHA or original != protocol():
        raise ValueError("Prior replay protocol or source drift")
    prior = read(PRIOR[-1])
    if prior["adapter"]["sha256"] != ADAPTER_SHA or prior["model_sha256"] != Q2_SHA256:
        raise ValueError("Changed Q2 or adapter")
    trials = {r.key: r for r in load("development")}
    requests, jobs = [], []
    for index, (case, mode, warmup) in enumerate(CASES):
        row = trials["q2-0-ev_" + case]
        example = PilotExample(**{field.name: row.case[field.name] for field in fields(PilotExample)})
        prompt = example.render_inkling()[0]
        prefix = committed_prefix(prompt)
        tail = prompt[len(prefix) :]
        reference = row.tokens
        server = reference["server"]
        pieces = reference["pieces"]
        if (
            key(prompt) != reference["prompt_sha256"]
            or server["cache_n"] != reference["prefix_tokens"]
            or server["predicted_n"] != len(pieces) + 1
            or any(not p or "\x00" in p for p in pieces)
            or len(row.observed["renders"]) != len(row.blocks)
            or row.metrics["content_word_ms"] is None
        ):
            raise ValueError("Cannot reproduce a development request")
        drafted, accepted = expected(pieces, mode, original["drafts"])
        job = {
            "index": index,
            "mode": mode,
            "warmup": warmup,
            "case": row.key,
            "prompt_sha256": key(prompt),
            "text_sha256": key(reference["text"]),
            "pieces_sha256": key("".join(p + "\x00" for p in pieces)),
            "prefix": server["cache_n"],
            "suffix": server["prompt_n"],
            "generated": server["predicted_n"],
            "drafted": drafted,
            "accepted": accepted,
            "removed": drafted - accepted,
        }
        jobs.append(job)
        requests.append(
            " ".join(
                map(
                    str,
                    [
                        index,
                        MODES.index(mode),
                        job["prefix"],
                        job["suffix"],
                        prefix.encode().hex(),
                        tail.encode().hex(),
                        job["text_sha256"],
                        job["pieces_sha256"],
                        drafted,
                        accepted,
                    ],
                )
            )
        )
    payload = "\n".join(requests) + "\n"
    manifest = {
        "scope": "development_smoke_no_held_effect_estimate",
        "prior_commits": [
            "5db02d12b1364f3223555cc2951abd6b69ac39b1",
            "72f633fbc353ac23b09e7ce8e6bba01f495d1fe5",
            "55ff33d26065e19b4c0f6323946407c8dfbd9bae",
        ],
        "prior_sha256": {str(p.relative_to(ROOT)): digest(p) for p in PRIOR},
        "prior_scripts_sha256": original["scripts"],
        "source_sha256": {name: digest(SCRIPTS / name) for name in SOURCES},
        "inputs": prior["adapter"] | {"model": Q2.name, "model_sha256": Q2_SHA256},
        "backend": {
            "release": RELEASE,
            "libraries": LIBRARIES,
            "headers": HEADERS,
            "flags": FLAGS,
            "placement": "resident_49_of_49_Metal_mmap_no_repack",
            "context": 1024,
            "batch": 256,
            "ubatch": 256,
            "threads": 4,
            "temperature": 0,
            "direct": True,
            "banned_id": 200008,
            "end_id": 200010,
            "limit": 56,
            "n_rs_seq": {"plain": 0, "all_other_modes": 4},
            "outputs": {"plain": 1, "all_other_modes": 5},
            "invalidation": "clear_each_request_drop_unverified_tail_before_accept_stop_on_failure",
        },
        "guard": {
            "min_free_pct": MIN_FREE,
            "min_free_plus_inactive_gib": MIN_GIB,
            "pressure": 1,
            "max_swap_growth_mib": 128,
            "timeout_s": TIME_LIMIT,
        },
        "audit": {
            "pass": "all_25_gate_end_parity_text_and_pieces_correct_depth_valid_clock_no_guard",
            "mismatch": "stop_retain_failed_prefix_no_new_text_or_ids",
            "forced": "replace_one_initial_early_draft_piece_with_Oh_for_each_rejection_depth",
            "controls": "fresh_plain_then_armed_and_proposals_then_fresh_plain_reversed",
            "warmup": "first_request_after_each_context_creation_excluded_only_from_timing_summary",
            "latency": "suffix_start_to_gated_tokens_with_unchanged_serial_synthesis_and_32ms_player",
            "fixed_cost": "armed_minus_mean_flanking_plain_per_prompt",
            "draft_cost": "trigger_through_target_bonus_minus_one_armed_step",
            "estimation": "descriptive_only_includes_first_batched_compile_no_hardware_playout",
        },
        "payload_sha256": key(payload),
        "modes": list(MODES),
        "jobs": jobs,
    }
    return manifest, payload, trials


def guard(sample, available, initial=None):
    start = initial or sample
    check_sample(sample, start["swap_mib"], start["free_pct"])
    if sample["free_pct"] < MIN_FREE or not math.isfinite(available) or available < MIN_GIB:
        raise RuntimeError("Insufficient headroom for resident Q2")


def headroom():
    data = subprocess.check_output(["vm_stat"], text=True, timeout=5)
    size = int(re.search(r"page size of (\d+) bytes", data)[1])
    pages = sum(int(re.search(rf"^Pages {name}:\s*(\d+)\.", data, re.MULTILINE)[1]) for name in ("free", "inactive"))
    return size * pages / (1 << 30)


def validate(job, row):
    mode = MODES.index(job["mode"])
    if set(row) != {
        "index",
        "mode",
        "setup_s",
        "prime_s",
        "total_s",
        "drafted",
        "accepted",
        "removed",
        "steps",
        "verification_s",
        "rollback_s",
        "generated",
        "valid",
        "text_equal",
        "pieces_equal",
        "times",
    }:
        raise ValueError("Invalid native row schema")
    if (
        row["mode"] != mode
        or not all(row[k] is True for k in ("valid", "text_equal", "pieces_equal"))
        or any(row[k] != job[k] for k in ("index", "drafted", "accepted", "removed", "generated"))
        or row["steps"] + row["accepted"] + 1 != row["generated"]
    ):
        raise ValueError(f"Failed generation parity or invalidation on request {job['index']}")
    times = row["times"]
    if (
        len(times) != row["generated"]
        or times != sorted(times)
        or times[-1] > row["total_s"]
        or any(not math.isfinite(t) or t < 0 for t in (*times, *(v for k, v in row.items() if k.endswith("_s"))))
        or min(times[0], row["setup_s"], row["prime_s"]) <= 0
        or bool(row["verification_s"]) != bool(row["drafted"])
        or bool(row["rollback_s"]) != bool(row["removed"])
    ):
        raise ValueError("Invalid native clock")
    first = 2 if job["mode"] == "comma" else 1
    for i in range(1, len(times)):
        if (times[i - 1] == times[i]) != (first < i <= first + job["accepted"]):
            raise ValueError("Incorrect draft release boundary")
    if row["drafted"] and row["verification_s"] + row["rollback_s"] > times[first] - times[first - 1] + 1e-8:
        raise ValueError("Verification or invalidation exceeds the recorded interval")


def replay(trial, row):
    reference = trial.tokens
    mapping = dict(zip([*reference["token_times"], reference["total_s"]], row["times"], strict=True))
    blocks = remap_blocks(trial, mapping.__getitem__)
    effect = shift(trial, Change(blocks, "native_smoke"))
    return {
        "onset_ms": trial.metrics["onset_ms"] - effect["onset"],
        "content_ms": trial.metrics["content_word_ms"] - effect["content"],
        "gap_ms": effect["after_gap"],
        "first_token_ms": row["times"][0] * 1000,
        "end_ms": row["total_s"] * 1000,
    }


def summarize(manifest, trials, rows):
    matched = {}
    counts = Counter()
    for job, result in zip(manifest["jobs"], rows, strict=True):
        validate(job, result)
        if job["warmup"]:
            continue
        case = job["case"]
        value = replay(trials[case], result)
        matched.setdefault(case, {}).setdefault(job["mode"], []).append((result, value))
        counts[result["removed"]] += 1
    fixed, draft = [], []
    for case, modes in matched.items():
        armed_row, armed = modes["armed"][0]
        plain = [v for _, v in modes["plain"]]
        baseline = {k: mean(v[k] for v in plain) for k in armed}
        fixed.append({"case": case, **{k: armed[k] - baseline[k] for k in armed}})
        for mode, results in modes.items():
            if mode in ("plain", "armed"):
                continue
            row, value = results[0]
            i = 2 if mode == "comma" else 1
            draft.append(
                {
                    "case": case,
                    "mode": mode,
                    "accepted": row["accepted"],
                    "removed": row["removed"],
                    "additional_over_one_step_ms": 1000
                    * (row["times"][i] - row["times"][i - 1] - armed_row["times"][i] + armed_row["times"][i - 1])
                    if row["drafted"]
                    else None,
                    "content_saved_vs_armed_ms": armed["content_ms"] - value["content_ms"],
                    "content_saved_vs_plain_ms": baseline["content_ms"] - value["content_ms"],
                    "gap_ms": value["gap_ms"],
                }
            )
    if set(counts) != {0, 1, 2, 3, 4} or len(fixed) != 4 or len(draft) != 10:
        raise ValueError("Missing rollback or paired controls")
    return {
        "scope": manifest["scope"],
        "passed": len(rows),
        "warmups": len(rows) - sum(counts.values()),
        "rollback_counts": {str(k): v for k, v in counts.items()},
        "armed_minus_plain": fixed,
        "draft": draft,
    }


def execute(manifest, payload, trials):
    first = memory_sample()
    guard(first, headroom())
    subprocess.run(
        ["colab-pool", "status"], timeout=30, check=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL
    )
    binary_hash = compile_target()
    if file_sha256(ADAPTER) != ADAPTER_SHA or file_sha256(Q2) != Q2_SHA256:
        raise ValueError("Changed weights")
    sample = memory_sample()
    available = headroom()
    guard(sample, available, first)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    folder = OUTPUT / f"attempt-{len(list(OUTPUT.glob('attempt-*'))):04d}"
    folder.mkdir(mode=0o700)
    result = folder / "rows.jsonl"
    samples = [first, sample]
    write_json(
        folder / "settings.json",
        {
            "protocol_sha256": digest(FROZEN),
            "binary_sha256": binary_hash,
            "available_gib": available,
            "os": platform.mac_ver()[0],
            "architecture": platform.machine(),
        },
    )
    started = monotonic()

    def record(value):
        samples.append(value)
        if monotonic() - started > TIME_LIMIT:
            raise RuntimeError("Native smoke exceeded its time budget")

    try:
        with TemporaryDirectory(dir=folder) as directory:
            request = Path(directory) / "input.txt"
            request.write_text(payload)
            command = [
                "/usr/bin/env",
                "-i",
                "PATH=/usr/bin:/bin",
                "OMP_NUM_THREADS=1",
                "VECLIB_MAXIMUM_THREADS=1",
                "GGML_NO_BACKTRACE=1",
                *(f"{k}={os.environ[k]}" for k in ("HOME", "TMPDIR", "USER") if k in os.environ),
                BINARY,
                Q2,
                ADAPTER,
                request,
                result,
            ]
            guard(memory_sample(), headroom(), first)
            with local_server(command, Path(os.devnull)) as proc:
                monitor_memory(proc, first, record)
                if proc.returncode != 0:
                    raise RuntimeError(f"Smoke stopped with status {proc.returncode}")
        summary = summarize(manifest, trials, lines(result))
        write_json(folder / "summary.json", summary)
        return folder
    finally:
        write_json(folder / "memory.json", {"samples": samples, "elapsed_s": monotonic() - started})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "prepare", "build", "run"), default="prepare", nargs="?")
    args = parser.parse_args()
    manifest, payload, trials = plan()
    if args.action == "freeze" and not FROZEN.exists():
        write_json(FROZEN, manifest)
    if manifest != read(FROZEN) or key(payload) != manifest["payload_sha256"]:
        raise ValueError("Frozen smoke plan drift")
    print(f"Frozen smoke {digest(FROZEN)}, {len(manifest['jobs'])} development requests")
    if args.action == "build":
        print(f"Linked offline {compile_target()}")
    if args.action == "run":
        print(execute(manifest, payload, trials))


if __name__ == "__main__":
    main()
