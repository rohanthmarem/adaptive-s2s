from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
from collections import Counter, defaultdict
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np

from scripts.ears_focus_audio import RATE, WEIGHTS, Gamma, Recognizer, Trace, split_pair, waveform
from scripts.ears_focus_data import (
    LOCK, SEAL, TERMINAL, WORK, digest, encode, fingerprint, immutable, inputs, prompts, recordings,
)
from scripts.ears_focus_decode import ROLES, SEED, Decoder, derange
from scripts.ears_focus_language import SentenceEncoder, locate, quoted

STAGES = ("listen", "project", "decode")
DEPENDENCIES = (
    "acoustic", "acoustic_tokens", "affect_onnx", "affect_runtime", "asr", "causal_frontend", "causal_prosody",
    "delivery_model", "delivery_words", "note_codec", "speaker_change", "streaming_affect", "tick_alignment",
    "types", "word_focus",
)
PACKAGES = ("numpy", "onnxruntime", "torch", "soundfile", "soxr", "av", "pyarrow", "tokenizers", "praat-parselmouth")


def plan(rows):
    modules = sorted(Path("scripts").glob("ears_focus*.py"))
    modules.extend(Path("src/adaptive_s2s") / f"{name}.py" for name in DEPENDENCIES)
    modules.extend(Path("scripts") / f"{name}.py" for name in (
        "spoken_reasoning_numbers", "guard_spoken_reasoning", "synthesis_focus_slot", "synthesis_focus_guard",
    ))
    return {
        "dataset": "https://huggingface.co/datasets/PolyAI/EARS-bench",
        "revision": "be9d8d4fc0606e92c3c0e6bd8cc21f3971e46817",
        "license": "CC-BY-NC-4.0",
        "scope": inputs(rows),
        "roles": ROLES,
        "seed": SEED,
        "code": {str(p): digest(p) for p in modules},
        "python": platform.python_version(),
        "versions": {p: version(p) for p in PACKAGES},
        "assets": WEIGHTS,
        "asr": "wav2vec2_base_960h_int8_greedy_16khz_unguided",
        "clock": "greedy_ctc_runs_20ms_midpoint_capped_60ms",
        "alignment_variants": {"gamma232_ami_ctc": ["tick_primary", "tick_matched_timing"]},
        "word_evidence": {
            "primary": {"gamma": .55, "acoustic": .45},
            "matched_timing": {"timing": .55, "acoustic": .45},
            "baseline": ["relative_pitch_q85", "relative_level_q80", "log_duration"],
            "acoustic": ["pitch", "level", "pitch_range", "postfocus_drop", "length_adjusted_duration"],
            "energy": "relative_level_q80",
            "gamma": "gamma232_libri_prom_focus_lag2",
            "timing": "gamma232_libri_prom_geometry_duration_only_lag2",
            "lexical": "recognized_tokens_no_times_or_punctuation",
            "lookahead_ms": 160,
            "padding": "complete_last_80ms_tick_then_two_silent_ticks",
            "comparison": {"relative_to_competitors": .68, "matched_non_target_words": .32},
        },
        "semantics": "alternative_question_overlap_wh_roles_and_minilm_for_correction_only",
        "terminal": {
            "baseline": "final_voiced_median_minus_prior",
            "primary": "final_register_rise_recoil_trend",
            "hold_primary_fixed": ["gamma", "timing", "matched_timing", "acoustic", "tick_primary", "tick_matched_timing"],
            "energy": "final_active_level_minus_median",
        },
        "silent": "seeded_uniform_option",
        "shuffled": "single_cycle_within_task_whole_audio_including_asr",
        "shifted": "same_asr_nonzero_circular_word_cue_shift_or_shuffled_terminal",
        "fallback": "seeded_uniform_on_failure_or_uniform_among_equal_maxima",
        "test_training": False,
        "measurements": "wall_and_process_ms_by_component_serial_single_cpu_batch_one",
        "references": [
            "https://www.homepages.ucl.ac.uk/~uclyyix/yispapers/Xu_Xu_JPhon2005.pdf",
            "https://www.homepages.ucl.ac.uk/~uclyyix/yispapers/Liu_Xu_ICPhS2007.pdf",
            "https://www.fon.hum.uva.nl/praat/manual/pitch_analysis_by_filtered_autocorrelation.html",
            "https://compling.cis.cornell.edu/mr249/papers/rooth-2016-alternative.pdf",
            "https://ocw.mit.edu/courses/mas-632-conversational-computer-systems-fall-2008/schmandt_txt_all.pdf",
            "https://huggingface.co/facebook/wav2vec2-base-960h",
            "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2",
        ],
    }


def pretty(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


class Timings:
    def __init__(self):
        self.times = defaultdict(lambda: [0., 0.])
        self.errors = []

    def measure(self, name, fn, *args):
        wall, cpu = perf_counter_ns(), process_time_ns()
        try:
            return fn(*args)
        finally:
            self.times[name][0] += (perf_counter_ns() - wall) / 1e6
            self.times[name][1] += (process_time_ns() - cpu) / 1e6

    def attempt(self, name, fn, *args):
        try:
            return self.measure(name, fn, *args)
        except (RuntimeError, OSError, ValueError, ArithmeticError) as exc:
            self.errors.append(f"{name}.{type(exc).__name__}")
            return None


def prepare(query, raw):
    waves = tuple(waveform(blob) for blob in raw)
    if query.count == 2 and len(waves) == 1:
        waves = split_pair(waves[0])
    if len(waves) != query.count:
        raise ValueError("Unexpected number of recordings")
    return waves


def listen(query, raw, model, clock):
    waves = clock.attempt("prepare", prepare, query, raw)
    clips = []
    for wave in waves or ():
        clip = {"samples": len(wave), "pcm": hashlib.sha256(wave).hexdigest()}
        heard = clock.attempt("asr", model, wave)
        if heard and heard[0]:
            clip["words"], clip["spans"] = heard
        else:
            clock.errors.append("no_words")
        trace = clock.attempt("contour", Trace.measure, wave)
        if trace is not None:
            if query.task in TERMINAL:
                clip["ending"] = clock.attempt("terminal", trace.endings) or {}
            elif clip.get("words"):
                clip["trace"] = trace.store()
                clip["acoustic"] = clock.attempt("acoustic", trace.words, *heard) or {}
        clips.append(clip)
    return clips


def project(query, raw, model, clock, previous):
    if query.task in TERMINAL or not previous:
        return [{} for _ in previous]
    waves = clock.measure("reload", prepare, query, raw)
    clips = []
    for wave, source in zip(waves, previous, strict=True):
        if source["pcm"] != hashlib.sha256(wave).hexdigest():
            raise ValueError("Waveform changed between stages")
        clip = {}
        clips.append(clip)
        words = source.get("words")
        if not words:
            continue
        hidden = clock.attempt("ticks", model.states, wave)
        if hidden is None:
            continue
        for key, head in (("gamma", model.head), ("timing", model.timing)):
            codes = clock.attempt(key, model.codes, head, hidden, words, source["spans"])
            clip[key] = codes or []
        spans = clock.attempt("clock", model.align, hidden, words, len(wave) / RATE)
        if not spans:
            clock.errors.append("no_tick_path")
            continue
        clip["tick_spans"] = spans
        clip["tick_gamma"] = clock.attempt("tick_gamma", model.codes, model.head, hidden, words, spans) or []
        clip["tick_timing"] = clock.attempt("tick_timing", model.codes, model.timing, hidden, words, spans) or []
        if "trace" in source:
            trace = Trace.load(source["trace"])
            measures = clock.attempt("tick_features", trace.words, words, spans)
            if measures:
                clip["tick_acoustic"] = measures["acoustic"]
    return clips


def decode(query, clips, donors, encoder, clock):
    decisions = {}
    current = clock.attempt("binding", Decoder, query, clips, encoder)
    displaced = clock.attempt("donor_binding", Decoder, query, donors, encoder)
    for role in ROLES:
        missing = role == "shuffled" or role == "shifted" and query.task in TERMINAL
        model = displaced if missing else current
        if model is None:
            model = Decoder(query, [])
        decision = clock.measure(role, model.predict, role)
        decisions[role] = asdict(decision)
    return decisions


def location(stage, q):
    return WORK / stage / f"{q.dataset}_{q.row:03}.json"


def read(stage, q, lock):
    record = json.loads(location(stage, q).read_bytes())
    if record["plan"] != lock or record["key"] != list(q.key) or record["stage"] != stage:
        raise ValueError("Mismatched checkpoint")
    return record


def compact(rows, lock):
    merged = {}
    for q in rows:
        raw = read("listen", q, lock)
        addon = read("project", q, lock)
        if addon["prior"] != fingerprint(raw):
            raise ValueError("Changed recognition checkpoint")
        clips = []
        for left, right in zip(raw["result"], addon["result"], strict=True):
            clips.append({k: v for k, v in (left | right).items() if k != "trace"})
        merged[q.key] = clips
    return merged


def execute(stage, rows, lock):
    if os.environ.get("EARS_FOCUS_GUARD") != str(os.getppid()):
        raise SystemExit("Run measurement under scripts/ears_focus_guard.py")
    if all(location(stage, q).is_file() for q in rows):
        for q in rows:
            read(stage, q, lock)
        print(stage, "already complete", len(rows), flush=True)
        return
    setup = Timings()
    model = setup.measure("init", {"listen": Recognizer, "project": Gamma, "decode": SentenceEncoder}[stage])
    print(stage, "initialization ms", setup.times["init"], flush=True)
    if stage == "decode":
        merged, donors = compact(rows, lock), derange(rows)
        stream = ((q, None) for q in rows)
    else:
        stream = recordings(rows)
    for i, (q, raw) in enumerate(stream, 1):
        if os.environ.get("EARS_FOCUS_GUARD") != str(os.getppid()):
            raise SystemExit("Lost memory supervisor")
        path = location(stage, q)
        prior = None
        if stage == "project":
            previous = read("listen", q, lock)
            prior = fingerprint(previous)
        if stage == "decode":
            pair = merged[q.key], merged[donors[q.key]]
            prior = fingerprint(pair)
        if path.exists():
            if read(stage, q, lock)["prior"] != prior:
                raise ValueError("Changed upstream results")
            continue
        clock = Timings()
        if stage == "listen":
            result = listen(q, raw, model, clock)
        elif stage == "project":
            result = project(q, raw, model, clock, previous["result"])
        else:
            result = decode(q, *pair, model, clock)
        record = {"stage": stage, "plan": lock, "key": q.key, "prior": prior, "result": result,
                  "ms": clock.times, "errors": clock.errors, "init_ms": dict(setup.times)}
        immutable(path, encode(record))
        setup.times.clear()
        if not i % 100:
            print(stage, i, flush=True)


def stats(values):
    data = np.asarray(values)
    return {"n": len(data), "p50": float(np.median(data)), "p95": float(np.quantile(data, .95)),
            "mean": float(np.mean(data)), "sum": float(np.sum(data))}


def timing_stats(pairs):
    wall, cpu = zip(*pairs, strict=True)
    return {"wall": stats(wall), "cpu": stats(cpu)}


def localization(q, clips):
    if q.task == "emphasis_clip":
        target = quoted(q.question)
        located = sum(locate(c.get("words", []), target) is not None for c in clips)
        return f"pair_located_{located}"
    if q.task == "stressed_word":
        words = clips[0].get("words", []) if clips else []
        found = sum(locate(words, quoted(o)) is not None for o in q.options)
        return f"stress_located_{found}_of_{len(q.options)}"
    return None


def summarize(rows, lock):
    merged, donors = compact(rows, lock), derange(rows)
    role_lines = {r: [] for r in ROLES}
    failures = {r: defaultdict(Counter) for r in ROLES}
    counts, errors, durations = Counter(), Counter(), defaultdict(list)
    measurements = defaultdict(list)
    disagreements = {r: Counter() for r in ROLES if r != "primary"}
    records = []
    for q in rows:
        clips, displaced = merged[q.key], merged[donors[q.key]]
        heard, projected, decoded = (read(stage, q, lock) for stage in STAGES)
        if decoded["prior"] != fingerprint((clips, displaced)) or set(decoded["result"]) != set(ROLES):
            raise ValueError("Changed inputs to the sealed decoder")
        records.append([fingerprint(record) for record in (heard, projected, decoded)])
        for role, decision in decoded["result"].items():
            role_lines[role].append(encode(q.record(decision["index"])))
            if role != "primary":
                disagreements[role][q.task] += decision["index"] != decoded["result"]["primary"]["index"]
            if decision["fallback"]:
                failures[role][q.task][decision["fallback"]] += 1
        times = {}
        for record in (heard, projected, decoded):
            errors.update(record["errors"])
            for key, pair in record["init_ms"].items():
                measurements[record["stage"] + "_" + key].append(pair)
            for key, pair in record["ms"].items():
                times[record["stage"] + "_" + key] = pair
        for key, pair in times.items():
            measurements[key].append(pair)
        for role in ("baseline", "primary", "tick_primary"):
            if decoded["result"][role]["fallback"]:
                continue
            parts = ["listen_prepare", "listen_contour", "decode_binding", "decode_" + role]
            if q.task in TERMINAL:
                parts.append("listen_terminal")
                kind = "terminal"
            else:
                parts.append("listen_asr")
                kind = "pair" if q.count == 2 else "single"
                if role == "tick_primary":
                    parts.extend(("project_ticks", "project_clock", "project_tick_gamma", "project_tick_features"))
                else:
                    parts.append("listen_acoustic")
                    if role == "primary":
                        parts.extend(("project_ticks", "project_gamma"))
            estimates = np.sum([times[k] for k in parts], axis=0)
            measurements["serial_sum_" + role + "_" + kind].append(estimates)
        counts["source_clips"] += len(q.sources)
        if key := localization(q, clips):
            counts[key] += 1
        counts["parts"] += len(clips)
        counts["shared_with_donor"] += bool({c["pcm"] for c in clips} & {c["pcm"] for c in displaced})
        counts["expected_word_parts"] += q.count if q.task not in TERMINAL else 0
        for clip in clips:
            durations[q.task].append(clip["samples"] / RATE)
            counts["asr_nonempty"] += bool(clip.get("words"))
            counts["words"] += len(clip.get("words", []))
            counts["tick_aligned"] += bool(clip.get("tick_spans"))
            counts["gamma_nonempty"] += bool(clip.get("gamma")) and all(clip["gamma"])
            counts["terminal_pitch"] += "question" in clip.get("ending", {})
    metrics = {"rows": len(rows), "counts": counts, "errors": errors, "fallback": failures,
               "primary_disagreement": disagreements,
               "seconds": {t: stats(v) for t, v in durations.items()},
               "ms": {key: timing_stats(values) for key, values in measurements.items()}}
    summary = WORK / "summary.json"
    immutable(summary, pretty(metrics))
    hashes = {}
    for role, lines in role_lines.items():
        path = WORK / f"{role}.jsonl"
        immutable(path, b"".join(lines))
        hashes[role] = digest(path)
    seal = {"plan": lock, "rows": len(rows), "sha256": hashes,
            "audit": fingerprint(records), "summary": digest(summary)}
    immutable(SEAL, pretty(seal))
    print(pretty(seal).decode())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["freeze", "check", *STAGES, "seal"])
    stage = parser.parse_args().stage
    rows = prompts()
    expected = pretty(plan(rows))
    if stage == "freeze":
        immutable(LOCK, expected)
    if LOCK.read_bytes() != expected:
        raise SystemExit("Frozen procedure or input metadata changed")
    lock = digest(LOCK)
    print(stage, lock, len(rows), flush=True)
    if stage == "seal":
        summarize(rows, lock)
    elif stage in STAGES:
        execute(stage, rows, lock)


if __name__ == "__main__":
    main()
