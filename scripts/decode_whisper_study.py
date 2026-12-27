from __future__ import annotations

import argparse
import json
import resource
import runpy
import sysconfig
import wave
from importlib.metadata import version
from pathlib import Path
from statistics import mean, median

import decode_release_guard as guard
from decode_whisper_probe import candidate
from spoken_reasoning import (
    ASR_REVISION,
    ASR_WEIGHTS,
    ROOT,
    digest,
    encode,
    sha,
    write_json,
)

DEST = ROOT / "experiments/decode/whisper/protocol.json"
PREFETCH = ROOT / "experiments/encoder_v6/prefetch_dev.json"
REGISTRY = ROOT / "experiments/synthesis/stream_protocol.json"
DEMO = ROOT / "out/live_v5/verified/e2e_report.json"
Q2 = ROOT / "out/decode/q2-residency"
CONTROLS = Q2 / "controls-optimized/rows.jsonl"
LIVE = [Q2 / f"live-{i}-optimized/rows.jsonl" for i in range(2)]
SYNTHETIC = ROOT / "out/synthesis/spoken_reasoning"
WHISPER = Path(sysconfig.get_path("purelib")) / "faster_whisper"
MODEL = (
    Path.home() / ".cache/huggingface/hub/models--Systran--faster-whisper-base.en/snapshots" / ASR_REVISION
)
TOKENIZER = "614a96b6a9660096e4f4e9fbe8860cd75ad250dce8e85a847998a3d6d48165d2"
TRANSCRIBE = "5d5ffb00018561d3d529b2c72e1d9f5fff055bea725f3cccc7c6c67f5cc8ffe4"
PREPEND = "\"'“¿([{-"
APPEND = "\"'.。,，!！?？:：”)]}、"
SAMPLES = 8 * 16000
PILOT = ROOT / "scripts/decode_whisper_pilot.py"


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def projection(path, tokenizer):
    raw = projected = invalidated = 0
    seen = set()
    for row in rows(path):
        text = row["segment"].strip()
        heard = row["heard"]
        if row["id"] in seen or heard != (" ".join(w["text"] for w in row["words"]).strip() or text):
            raise ValueError("Unexpected recognition archive")
        seen.add(row["id"])
        ids = tokenizer.encode(" " + text)
        proposal = candidate([{"tokens": ids}], tokenizer, PREPEND, APPEND)
        raw += bool(text) and text == heard
        projected += bool(proposal) and proposal == heard
        invalidated += text == heard and proposal != heard
    return {"n": len(seen), "segment_exact": raw, "projection_exact": projected, "lost_exact": invalidated}


def synthetic():
    import tokenizers

    if digest(WHISPER / "tokenizer.py") != TOKENIZER or digest(WHISPER / "transcribe.py") != TRANSCRIBE:
        raise ValueError("Recheck installed Whisper tokenizer, punctuation and timestamp order")
    module = runpy.run_path(str(WHISPER / "tokenizer.py"))
    tokenizer = module["Tokenizer"](tokenizers.Tokenizer.from_file(str(MODEL / "tokenizer.json")), False)
    return {name: projection(SYNTHETIC / name / "asr.jsonl", tokenizer) for name in ("calibration", "held")}


def pcm(meeting, tick):
    path = ROOT / "data/conversation/ami_scenario/audio_samples" / f"{meeting}.Mix-Headset.wav"
    with wave.open(str(path)) as source:
        channels = source.getnchannels()
        if source.getframerate() != 16000 or channels not in (1, 2) or source.getsampwidth() != 2:
            raise ValueError("Expected 16 kHz mono or stereo PCM16 AMI mix")
        source.setpos(tick * 1280 - SAMPLES)
        data = source.readframes(SAMPLES)
    if len(data) != SAMPLES * 2 * channels:
        raise ValueError("Truncated AMI clip")
    return data


def selection(accepted):
    if len(accepted) != 30:
        raise ValueError("Expected the published 30 accepted development pauses")
    ordered = sorted(accepted, key=lambda row: (row["off"]["elapsed_ms"], row["meeting"], row["tick"]))
    selected = []
    for position, order in zip((15, 3, 11, 18, 26), ("warm", "AB", "BA", "BA", "AB"), strict=True):
        row = ordered[position]
        meeting, tick = row["meeting"], row["tick"]
        selected.append(
            {
                "meeting": meeting,
                "tick": tick,
                "order": order,
                "historical_check_and_asr_ms": round(row["off"]["elapsed_ms"], 3),
                "pcm16_sha256": sha(pcm(meeting, tick)),
            }
        )
    return selected


def prompt_timings():
    return [row["server"]["prompt_ms"] for row in rows(CONTROLS)]


def opportunity():
    registered = read(REGISTRY)["data"]["files"]
    for path in (DEMO, CONTROLS, *LIVE):
        if digest(path) != registered[str(path.relative_to(ROOT))]:
            raise ValueError("Prompt timings or demonstration changed")
    samples = prompt_timings()
    live = [{r["id"]: r["server"]["prompt_ms"] for r in rows(path)} for path in LIVE]
    demos = []
    for row in read(DEMO)["live_e2e_audio_demos"]:
        key = f"{row['speaker']}_{row['sentence_code']}"
        latency = row["latency_ms"]
        demos.append(
            {
                "id": key,
                "asr_ms": latency["asr"],
                "prosody_ms": latency["prosody"],
                "separate_q2_prompt_ms": [run[key] for run in live],
            }
        )
    timing = read(PREFETCH)
    accepted = [r for r in timing["trials"] if r["off"]["confirmed"]]
    if not timing["paired_parity"] or len(samples) != 134 or len(demos) != 4:
        raise ValueError("Mismatched evidence panels")
    estimates = []
    for fraction in (0.5, 0.75, 0.9, 1.0):
        lead = (100 + 40 * (1 - fraction)) / fraction
        estimates.append(
            {
                "all_turn_hit_fraction": fraction,
                "required_mean_hidden_per_hit_ms": round(lead, 3),
                "net_if_200ms_lead": round(
                    fraction * mean(min(v, 200) for v in samples) - 40 * (1 - fraction), 3
                ),
            }
        )
    return {
        "development": {
            "pauses": len(timing["trials"]),
            "accepted": len(accepted),
            "meetings": len({r["meeting"] for r in accepted}),
            "smart_turn_plus_asr_ms": timing["models"]["off"]["accepted_wall_p50_p95_ms"],
            "always_minus_off_median_ms": timing["models"]["always"]["accepted_paired_median_delta_ms"],
            "predicted_minus_off_median_ms": timing["models"]["predicted"]["accepted_paired_median_delta_ms"],
            "alignment_ms": None,
        },
        "v5_examples": demos,
        "prosody_full_overlap_limit_mean_ms": round(mean(d["prosody_ms"] for d in demos), 3),
        "q2_prompt_ms": {
            "n": len(samples),
            "min": min(samples),
            "median": median(samples),
            "max": max(samples),
        },
        "hypothetical_100ms_target_all_turns_offered_40ms_miss_zero_contention": estimates,
        "synthetic_final_segment_reencoded_with_leading_space_without_original_ids": synthetic(),
        "pilot": selection(accepted),
    }


def protocol():
    if (MODEL / "model.bin").stat().st_size != 145216508:
        raise ValueError("Missing or incomplete local base.en weights")
    files = [
        PREFETCH,
        REGISTRY,
        DEMO,
        CONTROLS,
        *LIVE,
        *(SYNTHETIC / name / "asr.jsonl" for name in ("calibration", "held")),
        ROOT / "scripts/v6_prefetch.py",
        ROOT / "scripts/v6_turns.py",
        ROOT / "src/adaptive_s2s/delivery_model.py",
        ROOT / "scripts/benchmark_spoken_reasoning.py",
        ROOT / "src/inkling_duplex/speech.py",
        ROOT / "src/adaptive_s2s/asr.py",
        ROOT / "scripts/spoken_reasoning.py",
        ROOT / "scripts/decode_release_guard.py",
        ROOT / "scripts/synthesis_focus_slot.py",
        ROOT / "scripts/synthesis_focus_guard.py",
        ROOT / "scripts/guard_spoken_reasoning.py",
        ROOT / "scripts/decode_whisper_probe.py",
        Path(__file__).resolve(),
        PILOT,
    ]
    return {
        "schema": 1,
        "references": [
            "https://github.com/SYSTRAN/faster-whisper/blob/v1.2.1/faster_whisper/transcribe.py",
            "https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/src/models/whisper.cc",
            "https://opennmt.net/CTranslate2/python/ctranslate2.models.Whisper.html",
        ],
        "sources": {str(path.relative_to(ROOT)): digest(path) for path in files},
        "whisper": {
            "model": "base.en",
            "revision": ASR_REVISION,
            "expected_weights_sha256": ASR_WEIGHTS,
            "config_json": digest(MODEL / "config.json"),
            "vocabulary_txt": digest(MODEL / "vocabulary.txt"),
            "tokenizer_json": digest(MODEL / "tokenizer.json"),
            "transcribe_py": TRANSCRIBE,
            "tokenizer_py": TOKENIZER,
            "packages": {
                p: version(p) for p in ("faster-whisper", "ctranslate2", "tokenizers", "numpy", "soxr")
            },
            "device": "cpu",
            "compute_type": "int8",
            "cpu_threads": 1,
            "workers": 1,
            "beam_size": 5,
            "word_timestamps": True,
            "asr_numeric_spacing": False,
            "temperature": 0,
            "language": "en",
        },
        "primary": "pre_alignment_joined_words_ready_to_authoritative_asr_return_ms",
        "nested_timing": "find_alignment_ms_within_alignment_ms",
        "scope": "opportunity_only_excludes_policy_prompt_equality_contention_synthesis_playback",
        "pilot_design": {
            "selection": "published_accepted_development_quartile_midpoints_by_wall_ms",
            "A": "unaltered_recognize_speech",
            "B": "same_call_with_temporary_instance_timing",
            "unit": "8s_ami_development_pause",
            "warmups": 1,
            "requests": 8,
            "max_cpu_threads": 1,
            "require": [
                "exact_live_text_and_word_times",
                "first_complete_timestamp_ending",
                "one_search_one_alignment",
            ],
            "mismatch": "zero_lead_and_charge_miss",
            "skipped": "zero_lead_in_denominator",
            "prompt_cap": "all_134_historical_q2_prompt_times_crossed_with_each_probe",
            "gate": "stop_alignment_only_if_optimistic_mean_below_100ms",
            "miss_ms_sensitivity": 40,
            "route_match_sensitivity": 0.75,
            "limits": {
                "rss_mib": 755,
                "seconds": 40,
                "swap_growth_mib": 0,
                "preflight_gib": 7.2,
                "free_swap_mib": 1000,
                "stable_s": 10,
                "start_pressure": 1,
            },
        },
        "evidence": opportunity(),
    }


def verify(freeze=False):
    result = protocol()
    if freeze and not DEST.exists():
        write_json(DEST, result)
    if read(DEST) != result:
        raise ValueError("Whisper preflight changed")
    print(encode({"protocol_sha256": digest(DEST), "evidence": result["evidence"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "verify"))
    action = parser.parse_args().action
    guard.CAP_MIB = 96
    resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
    guard.run(lambda: verify(action == "freeze"))
