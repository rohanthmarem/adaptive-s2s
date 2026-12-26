from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from benchmark_policy_check_asr import decode_recordings
from policy_check_data import DATA, DEST, digest

MODEL = "Systran/faster-whisper-base.en"
REVISION = "3d3d5dee26484f91867d81cb899cfcf72b96be6c"
WEIGHTS = "2a166925539a16005f14ff328359f9b9adb9dc4fb631bb3b227526862e93e2ef"
RESULTS = Path("experiments/policy/check_whisper.json")


def sample(rows):
    return [row for row in rows if hashlib.sha256(row["key"].encode()).digest()[0] < 64]


def decoded(args, rows):
    import ctranslate2
    import faster_whisper
    from huggingface_hub import hf_hub_download

    options = {
        "language": "en",
        "condition_on_previous_text": False,
        "without_timestamps": True,
        "max_new_tokens": 64,
        "beam_size": 1,
        "temperature": 0.0,
    }
    config = {
        "decoder": "whisper_cpu_fp32",
        "weights": WEIGHTS,
        "revision": REVISION,
        "options": options,
        "faster_whisper": faster_whisper.__version__,
        "ctranslate2": ctranslate2.__version__,
    }
    model = None

    def recognize(audio):
        nonlocal model
        if model is None:
            path = Path(hf_hub_download(MODEL, "model.bin", revision=REVISION, local_files_only=True)).parent
            if digest(path / "model.bin") != WEIGHTS:
                raise ValueError("Wrong Whisper checkpoint")
            model = faster_whisper.WhisperModel(
                str(path),
                device="cpu",
                cpu_threads=1,
                num_workers=1,
                compute_type="float32",
                local_files_only=True,
            )
        chunks, _ = model.transcribe(audio, **options)
        return " ".join(part.text.strip() for part in chunks).strip()

    return decode_recordings(args, rows, "whisper", config, recognize)


def evaluate_coverage(conditioned, planner, experiment):
    import numpy as np
    from benchmark_policy_check import paired_ap, shuffle_report
    from benchmark_policy_check_asr import restore_abstentions
    from benchmark_policy_planner import decisions, ranking

    ev = restore_abstentions(conditioned, experiment)
    punctuated = np.array(["?" in row["text"] for row in conditioned])
    protected = np.array([row["protected_reference"] for row in conditioned])
    if any(row["active"] and "?" in row["text"] for row in conditioned):
        raise ValueError("A marked ASR question must never receive a redundant hint")
    certain = max(float(ev.fused.max()), float(ev.words.max()), ev.threshold) + 1
    words = np.where(punctuated, certain, ev.words)
    fused = np.where(punctuated, certain, ev.fused)
    text_hints = ev.words >= ev.threshold
    voice_hints = ev.fused >= ev.threshold
    return {
        "n": len(ev.y),
        "positive": int(ev.y.sum()),
        "strength": planner.strength,
        "asr_mark": ranking(ev.y, punctuated.astype(float)) | decisions(ev.y, punctuated),
        "asr_mark_or_text_hint": ranking(ev.y, words) | decisions(ev.y, words >= ev.threshold),
        "asr_mark_or_fused_hint": ranking(ev.y, fused) | decisions(ev.y, fused >= ev.threshold),
        "paired_effect": paired_ap(ev.rows, ev.y, words, fused),
        "protected_reference": {
            "n": int(protected.sum()),
            "marked": int((punctuated & protected).sum()),
            "hints_added_by_audio": int((protected & ~text_hints & voice_hints).sum()),
        },
        "withdrawn_hints": decisions(ev.y, text_hints & ~voice_hints),
        "added_hints": decisions(ev.y, ~text_hints & voice_hints),
        "eligible_without_mark": experiment.metrics(),
        "eligible_same_speaker_same_asr_word_count": shuffle_report(experiment),
    }


def report(args):
    from dataclasses import replace

    import torch
    from benchmark_policy_check import evaluate, load_experiment
    from benchmark_policy_check_asr import condition
    from benchmark_policy_check_v5 import replay
    from calibrate_policy_check import CALIBRATION
    from train_policy_check import ARTIFACT

    from adaptive_s2s.causal_prosody import load_causal_student

    torch.set_num_threads(1)
    planner, budget, all_rows, _, meta = load_experiment(args.data, ARTIFACT, "test")
    calibration = json.loads(CALIBRATION.read_text())
    if calibration["source_sha256"] != digest(ARTIFACT):
        raise ValueError("The original planner changed")
    balanced = replace(planner, strength=calibration["strength"])
    rows = sample(all_rows)
    transcripts, hashes = decoded(args, rows)
    conditioned, stats = condition(rows, transcripts)
    active = [r for r in conditioned if r["active"]]
    student, quantiles, fingerprint = load_causal_student(args.checkpoint)
    if (
        fingerprint
        != json.loads(Path("experiments/ranking/v5_ranking_metrics.json").read_text())["checkpoint_sha256"]
    ):
        raise ValueError("Use frozen v5 evidence")
    with torch.inference_mode():
        screened = [clean for _, clean, _, _ in replay(args.sbc, active, planner, student, quantiles)]
    results = {
        "policy_sha256": digest(ARTIFACT),
        "calibration_sha256": digest(CALIBRATION),
        "input_sha256": meta["sha256"],
        "sample_sha256": hashlib.sha256("\n".join(r["key"] for r in rows).encode()).hexdigest(),
        "v5_sha256": fingerprint,
        "asr_model": MODEL,
        "asr_revision": REVISION,
        "transcript_cache_sha256": hashes,
        "asr": stats,
        "eligible_weak_mismatches": 0,
    }
    for name, variant in [("original", planner), ("balanced", balanced)]:
        ev = evaluate(screened, variant, budget)
        results[name] = evaluate_coverage(conditioned, variant, ev)
        print(name, results[name]["paired_effect"], flush=True)
    return results


def main():
    from policy_ami import CHECKPOINT

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEST)
    parser.add_argument("--sbc", type=Path, default=DATA)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()
    result = report(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, sort_keys=True, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
