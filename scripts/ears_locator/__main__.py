from __future__ import annotations

import argparse
import json
import os
import subprocess
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

from scripts.ears_focus_audio import WEIGHTS, Recognizer
from scripts.ears_focus_data import digest, encode, fingerprint, immutable
from scripts.ears_locator.analysis import LIMITS, RESCUE, asr_errors, choose, evaluation, learn, quantiles, rescue, retrieve
from scripts.ears_locator.corpus import AMI, PER_TEAM, SEED, SELECTION, Trials, envelope, panel, waveform
from scripts.ears_locator.search import ARMS, Pronounce

WORK = Path("out/ears_locator")
ROOT = Path("experiments/ears/locator")
CODE = Path("scripts/ears_locator")
PLAN = ROOT / "design.json"
MODEL = WORK / "model.json"
LOCK = ROOT / "fit.json"
HELD = ROOT / "verification.json"
STAGES = ("listen", "fit", "verify")


def pretty(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()


def read(path):
    return json.loads(path.read_bytes())


def stamp(directory, names):
    return {str(directory / name): digest(directory / name) for name in names}


def protocol(partitions):
    import espeakng_loader

    dependencies = stamp(CODE, ["__main__.py", "guard.py", "analysis.py", "corpus.py", "search.py"])
    dependencies.update(stamp(Path("scripts"), ["ears_focus_language.py", "ears_focus_audio.py", "ears_focus_data.py",
                                               "ears_focus_guard.py", "spoken_reasoning_numbers.py"]))
    meetings = {r["meeting"]: r["speakers"] for r in read(AMI / "manifest.json") if r["split"] == "train"}
    return {
        "code": dependencies,
        "versions": {p: version(p) for p in ("numpy", "rapidfuzz", "onnxruntime", "espeakng-loader", "soundfile")},
        "asr": WEIGHTS["asr"],
        "pronunciation": {"voice": "en-us", "lib": digest(Path(espeakng_loader.get_library_path())),
                          "en_dict": digest(Path(espeakng_loader.get_data_path()) / "en_dict")},
        "scope": "AMI_scenario_training_only",
        "source_sha256": SELECTION,
        "roster_sha256": digest(AMI / "manifest.json"),
        "partition_seed": SEED, "per_team_cap": PER_TEAM,
        "partitions": {
            name: {"teams": len({r["team"] for r in rows}), "turns": len(rows),
                   "rostered_speakers": len({s for r in rows for s in meetings[r["meeting"]].values()}),
                   "seconds": sum(r["samples"] for r in rows) / 16000,
                   "order": fingerprint([r["pcm"] for r in rows])}
            for name, rows in partitions.items()
        },
        "reference": "AMI_manual_words_forced_aligned_timestamps_on_real_meeting_speech",
        "asr_input": "waveform_only_no_prompts_no_forced_path_no_reference_words",
        "per_turn": {"positive": "up_to_five_distinct_words_and_one_adjacent_pair",
                     "negative_per_positive": ["nearest_absent_pronunciation", "distant_absent_control"],
                     "negative_vocabulary": "fit_partition_only", "absence": "not_in_turn_reference"},
        "search": {"width": [1, 2, 3], "all_arms": ARMS, "primary": "checked",
                   "acoustic_evidence": ["asr_span_duration", "local_pace", "interword_gaps", "relative_frame_power"],
                   "text_control": "same_fit_same_candidates_no_time_or_power",
                   "duration_control": "text_plus_asr_intervals_and_local_rate_without_power",
                   "activity": {"floor_db": -75, "relative_to_p90_db": -18},
                   "closest_absent": "max_phone_similarity_to_any_reference_unigram_or_bigram_gte_two_thirds",
                   "expansion": "current_first_checked_on_reject",
                   "rescue": {"fit_cut_on": "only_calibration_rejects_of_current", "limits": RESCUE,
                              "if_infeasible": "keep_current_and_reject_all_additions"}},
        "reference_hit": {"min_iou": .30, "max_center_ms": 160, "repeats": "any"},
        "estimator": {"solver": "l2_logistic_newton", "penalty": 8, "fit": "fit_only",
                      "target": "one_highest_temporal_iou_hit_per_reference_occurrence"},
        "cuts": {"source": "calibrate_only", "grid": [0, 1, .01], "limits": LIMITS, "goal": "recall",
                 "if_infeasible": "flag_and_report_best_f0.5"},
        "metrics": ["precision", "recall", "near_fpr", "random_fpr", "timing_all_accepted_positives",
                    "matched_accepted_timing", "unaltered_rejection_denominators", "greedy_word_error_rate"],
        "runtime": "single_worker_joint_search_all_arms_warm_pronunciation_cache_excluding_asr",
        "paired_ci": {"cluster": "team", "draws": 10000, "seed": 12271110},
        "references": [
            "https://groups.inf.ed.ac.uk/ami/corpus/annotation.shtml",
            "https://groups.inf.ed.ac.uk/ami/corpus/transcription.shtml",
            "https://www.clsp.jhu.edu/wp-content/uploads/2015/11/asru2013_proxy_keyword.pdf",
            "https://aclanthology.org/A00-2038/",
            "https://github.com/espeak-ng/espeak-ng/blob/master/src/include/espeak-ng/speak_lib.h",
            "https://huggingface.co/facebook/wav2vec2-base-960h",
        ],
    }


def authorized():
    if os.environ.get("LOCATOR_SUPERVISOR") != str(os.getppid()):
        raise SystemExit("Measurement requires the guarded worker")


def record_path(row):
    return WORK / "asr" / (row["pcm"] + ".json")


def extract(partitions):
    model = None
    stamp = digest(PLAN)
    for name, rows in partitions.items():
        for i, row in enumerate(rows):
            authorized()
            path = record_path(row)
            if path.exists():
                continue
            if model is None:
                model = Recognizer()
            wave = waveform(row)
            start = perf_counter_ns()
            words, spans = model(wave)
            elapsed = perf_counter_ns() - start
            times, levels = envelope(wave)
            immutable(path, encode({"design": stamp, "pcm": row["pcm"], "words": words, "spans": spans,
                                    "times": times, "levels": levels, "asr_ms": elapsed / 1e6}))
            if (i + 1) % 50 == 0:
                print(name, i + 1, flush=True)
        print("ASR complete", name, len(rows), flush=True)


def records(rows):
    expected = digest(PLAN)
    for row in rows:
        authorized()
        cache = read(record_path(row))
        if cache["design"] != expected or cache["pcm"] != row["pcm"]:
            raise ValueError("Incompatible speech evidence")
        yield row, cache


def evidence(rows):
    return fingerprint([digest(record_path(r)) for r in rows])


def train(parts):
    trials = Trials(parts["fit"], Pronounce())
    models = learn(records(parts["fit"]), trials)
    predictions, setup = retrieve(records(parts["calibrate"]), trials, models)
    selected = {a: choose(predictions, a) for a in ("phones", "text", "duration", "checked")}
    selected["rescue"] = rescue(predictions)
    thresholds = {k: r["cut"] for k, r in selected.items()}
    immutable(MODEL, pretty({"models": models, "thresholds": thresholds}))
    report = evaluation(predictions, setup, thresholds)
    immutable(WORK / "calibration.json", pretty({"metrics": report["metrics"], "pairs": report["pairs"]}))
    receipt = {
        "design": digest(PLAN), "model": digest(MODEL), "choices": selected,
        "fit_candidates": models["candidates"], "fit_positive": models["positive"],
        "fit_asr": evidence(parts["fit"]), "calibrate_asr": evidence(parts["calibrate"]),
        "calibration": digest(WORK / "calibration.json"),
    }
    immutable(LOCK, pretty(receipt))
    print("fit", digest(LOCK), thresholds, flush=True)


def frozen(parts):
    committed = subprocess.check_output(["git", "show", f"HEAD:{LOCK}"], stdin=subprocess.DEVNULL, timeout=5)
    stamp = read(LOCK)
    if (committed != LOCK.read_bytes() or stamp["design"] != digest(PLAN) or stamp["model"] != digest(MODEL)
            or stamp["fit_asr"] != evidence(parts["fit"]) or stamp["calibrate_asr"] != evidence(parts["calibrate"])):
        raise ValueError("Freeze and commit the independent selection before verification")
    return read(MODEL)


def verify(parts):
    model = frozen(parts)
    trials = Trials(parts["fit"], Pronounce())
    held = parts["verify"]
    all_queries, setup = retrieve(records(held), trials, model["models"])
    results = evaluation(all_queries, setup, model["thresholds"])
    immutable(WORK / "verification.jsonl", b"".join(map(encode, all_queries)))
    report = {"design": digest(PLAN), "fit": digest(LOCK), "asr": evidence(held),
              "turns": len(held), "queries": digest(WORK / "verification.jsonl"),
              "recognition": asr_errors(records(held)),
              "asr_ms": quantiles([c["asr_ms"] for _, c in records(held)]), **results}
    immutable(HELD, pretty(report))
    print("verified", digest(HELD), len(all_queries))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["register", *STAGES])
    stage = parser.parse_args().stage
    parts = panel()
    design = pretty(protocol(parts))
    if stage == "register":
        immutable(PLAN, design)
        print(PLAN, digest(PLAN), read(PLAN)["partitions"])
        return
    if PLAN.read_bytes() != design:
        raise ValueError("Experiment specification changed")
    authorized()
    committed = subprocess.check_output(["git", "show", f"HEAD:{PLAN}"], stdin=subprocess.DEVNULL, timeout=5)
    if committed != design:
        raise ValueError("Commit the protocol before data collection")
    {"listen": extract, "fit": train, "verify": verify}[stage](parts)


if __name__ == "__main__":
    main()
