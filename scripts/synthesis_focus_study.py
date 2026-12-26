from __future__ import annotations

import argparse
import json
import random
from importlib.metadata import version

from spoken_reasoning import ASR_WEIGHTS, GRAPH, KERNELS, ROOT, VOICES, digest, encode, sha, write_json
from inkling_duplex.synthesis_focus import GAIN_DB, MAX_EXTRA, MODES, RATE, RISE_ST, STRETCH, WordTarget
from inkling_duplex.synthesis_focus_kokoro import WORD

OUT = ROOT / "out/synthesis/focus"
RESULTS = ROOT / "experiments/synthesis"
PROTOCOL = RESULTS / "focus_protocol.json"
PHASE5 = ROOT / "scripts/phase5_extra_scenarios.json"
BUNDLE = ROOT / "out/synthesis/streaming/bundle"
BASELINE = ROOT / "out/synthesis/accelerate"
SEED = 67521
SPEAKERS = ("af_heart", "am_michael")
SPEEDS = (0.94, 1.0, 1.05)
ARMS = ("neutral", *(f"{mode}_{side}" for mode in MODES for side in ("a", "b")))
PANEL = (
    ("Maya booked the early train to Boston.", "Maya", "Boston"),
    ("You asked for the blue folder, not the green one.", "blue", "green"),
    ("We moved the meeting from Monday to Friday.", "Monday", "Friday"),
    ("The scanner needs a new battery tonight.", "scanner", "battery"),
    ("I said to save the file, not send it.", "save", "send"),
    ("We can switch rooms without changing the booking.", "switch", "booking"),
    ("Please bring coffee for the morning shift.", "coffee", "morning"),
    ("I'll call the clinic before the pharmacy.", "clinic", "pharmacy"),
    ("That was her idea, not mine.", "her", "mine"),
    ("The older draft still has the revised numbers.", "older", "revised"),
    ("The small parcel goes to the front office.", "small", "front"),
    ("The late bus leaves from the lower platform.", "late", "lower"),
    ("You can email the receipt or print a copy.", "email", "print"),
    ("Book the morning flight and call me in the morning.", "morning", "morning"),
    ("Move the chair, then move the table.", "Move", "move"),
    ("She found your notebook. I brought mine.", "found", "mine"),
)
REPLIES = (
    ("p5_hf26", "firm", "copies", "fair"),
    ("p5_hf27", "hesitant", "separate", "easier"),
    ("p5_hf30", "firm", "sewing", "Tuesday"),
    ("p5_ss27", "sarcastic", "groceries", "street"),
    ("p5_fs21", "fearful", "original", "dates"),
    ("p5_fs25", "surprised", "say", "page"),
    ("p5_q17", "sad", "disappointing", "story"),
    ("p5_q21", "neutral", "new", "joining"),
)


def case(name, suite, text, a, b):
    spelling = [WORD.fullmatch(t).group(1).replace("’", "'") for t in text.split()]
    lower = [t.lower() for t in spelling]
    left = lower.index(a.lower())
    right = len(lower) - lower[::-1].index(b.lower()) - 1
    if not left < right:
        raise ValueError(f"Expected distinct words in order for {name}")
    return dict(
        id=name, suite=suite, text=text, words=spelling, targets={"a": left, "b": right},
    )


def corpus():
    cases = [case(f"contrast-{i:02}", "contrast", *row) for i, row in enumerate(PANEL)]
    source = {
        r["id"]: r for group in json.loads(PHASE5.read_text()).values() for r in group if r["split"] == "eval"
    }
    for name, condition, a, b in REPLIES:
        item = source[name]
        text = item["replies"][condition] if "replies" in item else item[condition + "_reply"]
        cases.append(case(name + "-" + condition, "phase5", text, a, b))
    return cases


def draws():
    batches = []
    for i, item in enumerate(corpus()):
        for j, speaker in enumerate(SPEAKERS):
            batches.append(item | {
                "voice": speaker, "speed": SPEEDS[(i + j) % len(SPEEDS)], "pair": f"{item['id']}-{speaker}",
            })
    random.Random(SEED).shuffle(batches)
    return batches


def target(row, arm):
    if arm == "neutral":
        return None
    if arm not in ARMS:
        raise ValueError("Unexpected treatment")
    index = row["targets"][arm.split("_")[-1]]
    return WordTarget(index, row["words"][index])


def clip_id(row, arm):
    return sha(encode([SEED, row["pair"], arm]).encode())[:20]


def manifest():
    return {
        "version": 1,
        "sources": {
            "duration": "https://arxiv.org/abs/2307.07062",
            "emphasis_evaluation": "https://www.isca-archive.org/ssw_2025/bauer25_ssw.pdf",
            "model": "https://github.com/hexgrad/kokoro/blob/main/kokoro/model.py",
            "phoneme_clock": "https://github.com/thewh1teagle/kokoro-onnx/blob/main/src/kokoro_onnx/sliding.py",
            "pause_behavior": "https://github.com/thewh1teagle/kokoro-onnx/blob/main/src/kokoro_onnx/pauses.py",
            "pulses": "https://www.fon.hum.uva.nl/praat/manual/Sound__To_PointProcess__periodic__cc____.html",
            "overlap_add": "https://www.fon.hum.uva.nl/praat/manual/overlap-add.html",
        },
        "model": {
            "reference": GRAPH, "accelerate": KERNELS, "voices": VOICES, "whisper_base_en": ASR_WEIGHTS,
            "full_utterance_stages": {
                "utterance.onnx": "0ee28dbbda44275cdf9a865623122bae2c1e71c32156e53b00e1c753429b8c5f",
                "vocoder.onnx": "96fe493a3cf4b333ec5cea79aea0e2f161ba782a51c1df1f1fcf69fb195bd2a7",
            },
            "versions": {name: version(name) for name in (
                "kokoro-onnx", "onnxruntime", "numpy", "soxr", "praat-parselmouth", "faster-whisper",
            )},
        },
        "control_code": {
            name: digest(ROOT / name) for name in (
                "src/inkling_duplex/synthesis_focus.py", "src/inkling_duplex/synthesis_focus_kokoro.py",
                "scripts/synthesis_focus_study.py", "scripts/synthesis_windows.py",
            )
        },
        "design": {
            "source": digest(PHASE5), "seed": SEED, "sentences": corpus(), "speakers": list(SPEAKERS),
            "speed_rotation": list(SPEEDS), "draws": len(draws()), "draw_order": sha(encode(draws()).encode()),
            "index_origin": 0, "same_pcm_per_pair": True, "arms": list(ARMS),
            "arms_order": "cyclic_by_draw", "drop_failed_draws": False,
            "primary": "accent", "secondary": ["level", "length"],
            "controls": ["neutral", "same_sentence_other_target", "unmodified_accelerate_graph"],
            "voiced_edit": {
                "peak_pitch_st": RISE_ST, "gain_db": GAIN_DB, "target_added_fraction": STRETCH,
                "max_added_samples": MAX_EXTRA, "rate": RATE,
                "max_periodic_extension_fraction": 0.4, "fallback": "level_only",
            },
            "alignment": "one_english_word_per_ipa_group_fail_closed_with_index_and_spelling",
            "latency": {
                "matched": "alternating_blocks_of_six_full_graph_vs_timed_graph_same_cpu_threads",
                "threads": [1, 4], "pool_workers": 1, "warm": True,
                "percentiles": [50, 95], "clock": "perf_counter_and_process_time",
                "include": ["render", "word_mapping", "local_dsp"], "exclude": ["decode", "device", "load"],
            },
            "affected": ["duration_ms", "f0_median_st", "f0_p90_st", "rms_db", "peak_8x", "boundary_jump"],
            "unaffected": ["exact_prefix", "exact_shifted_suffix", "unchanged_unselected_word"],
            "asr": {
                "model": "faster-whisper-base.en", "precision": "int8", "device": "cpu", "beam": 5,
                "primary_arms": ["neutral", "accent_a", "accent_b"],
                "scores": ["word_error_rate", "target_recall", "new_error_turns", "alignment_coverage"],
            },
            "detector": {
                "source": "frozen_v6_held_out_evaluation_only", "word_clock": "independent_ASR",
                "primary": "(score_a_minus_b_in_a)-(score_a_minus_b_in_b)",
                "alignment": "word_level_levenshtein_exact_matches_exclude_ambiguous_repeated_words",
                "tie_credit": 0.5, "missing": "report_coverage_and_count_as_failures_in_strict_rate",
                "secondary": ["within_clip_choice", "target_lift_over_neutral", "level", "length"],
                "interval": "paired_sentence_cluster_bootstrap_5000_seed_67521",
                "tune": False, "human_judgments": False,
            },
            "checks_for_followup": {
                "minimum_mapped_fraction": 0.9, "max_non_target_changes": 0,
                "new_8x_overrange": 0, "max_added_wer": 0.01, "max_warm_dsp_p95_ms": 10,
                "detector_strict_rate_lower_ci_gt": 0.5, "default_change": False,
            },
        },
    }


def frozen():
    expected = json.loads(PROTOCOL.read_text())
    if expected != manifest():
        raise ValueError("The registered focus controls, sentences or environment changed")
    return digest(PROTOCOL)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    if parser.parse_args().freeze:
        if PROTOCOL.exists():
            raise SystemExit("The focus protocol is already frozen")
        write_json(PROTOCOL, manifest())
    print(frozen(), len(draws()), len(ARMS))
