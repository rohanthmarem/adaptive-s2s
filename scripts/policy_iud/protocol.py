import argparse
import importlib.metadata
import os
import platform
import subprocess
from pathlib import Path

from policy_iud import EXP, ROOT, SPLIT, WORK, check, read, save, sha
from policy_iud.audio import DIGESTS, MANIFEST, recordings
from policy_iud.options import CHOICES, CONTRACT, REQUESTS, TRAIN, checked
from policy_iud.reference import ALIGNMENTS, AUDIT
from policy_iud.respond import REPORT

DESIGN = EXP / "design.json"
LOCK = EXP / "lock.json"
SEAL = EXP / "seal.json"
SCORES = EXP / "score.json"
GUARD = EXP / "compute.json"
REPLAY = os.environ.get("POLICY_IUD_REPLAY") == "1"
OUT = WORK / ("replay" if REPLAY else "study")
CHUNK = 20
STAGES = ("v5", "guided", "gamma", "asr", "features", "predict", "score")
ASSETS = read(DESIGN)["acoustics"]
GAMMA = ROOT / ASSETS["gamma"]
PROFILE = (ROOT / ASSETS["emphasis"]).with_name("expanded.json")
CLOCK = ROOT / ASSETS["clock"]
CONDITIONS = tuple(read(DESIGN)["conditions"])
PACKAGES = (
    "numpy", "scipy", "torch", "onnxruntime", "soxr", "faster-whisper", "ctranslate2", "tokenizers",
    "huggingface-hub",
)


def inputs():
    requests = checked(REQUESTS)
    fit = checked(TRAIN)
    choices = checked(CHOICES)
    meta = recordings()
    if len(set(r["id"] for r in meta)) != len(meta) or set(r["id"] for r in meta) != set(requests):
        raise ValueError("Mismatched recording identities")
    if any(requests[k] != r["word_id"] for k, r in fit.items()) or set(requests.values()) != set(choices):
        raise ValueError("Incorrect instruction identities")
    check(ALIGNMENTS, read(AUDIT)["times"])
    if len(fit) != 560 or len(meta) != 1540 or set(read(ALIGNMENTS)) != set(requests):
        raise ValueError("Expected complete train and test manifests")


def sources():
    references = (
        DESIGN, SPLIT, REPORT, AUDIT, CONTRACT, DIGESTS,
        ROOT / "experiments/encoder_v6/transition_design.json",
        ROOT / "experiments/policy/spoken/paired/protocol.json",
        ROOT / "scripts/policy_reply_pilot/__init__.py",
        ROOT / "src/inkling_duplex/speech.py",
    )
    scripts = (
        "guard_spoken_reasoning", "decode_live_asr_study", "decode_note_process_study",
        "synthesis_focus_slot", "synthesis_focus_guard", "reasoning_branch_tokens",
    )
    audio = (
        "causal_prosody", "causal_frontend", "delivery_model", "affect_runtime", "affect_onnx",
        "streaming_affect", "acoustic_tokens", "speaker_change", "asr", "word_focus", "focus_cue",
        "tick_alignment", "delivery_words", "acoustic", "types",
    )
    paths = [
        *references, *Path(__file__).resolve().parent.glob("*.py"), *(ROOT / "tests").glob("test_policy_iud*.py"),
        *(ROOT / "scripts" / f"{p}.py" for p in scripts),
        *(ROOT / "src/adaptive_s2s" / f"{p}.py" for p in audio),
    ]
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def whisper_path(spec):
    return Path.home() / ".cache/huggingface/hub/models--Systran--faster-whisper-base.en/snapshots" / spec["revision"]


def assets():
    from policy_reply_pilot import runtime

    existing = runtime()
    known = read(ROOT / "experiments/encoder_v6/transition_design.json")["inputs"]
    names = [GAMMA / "ticks.onnx", GAMMA / "readout.pt", PROFILE, CLOCK, PROFILE.with_name("focus.npz")]
    digests = {str(p.relative_to(ROOT)): existing["assets"][str(p.relative_to(ROOT))] for p in names}
    for arm, name in (("v5", "v5"), ("guided", "guided_medium232")):
        if ASSETS[arm] != known[name]["path"]:
            raise ValueError("Changed encoder checkpoint")
        digests[ASSETS[arm]] = known[name]["sha256"]
    for path, digest in digests.items():
        check(ROOT / path, digest)
    spec = existing["asr"]
    folder = whisper_path(spec)
    local = {p.name: sha(p) for p in folder.iterdir() if p.is_file()}
    if local["model.bin"] != spec["model_sha256"] or not {"config.json", "tokenizer.json", "vocabulary.txt"} <= local.keys():
        raise ValueError("Unrecognized local ASR snapshot")
    return {"acoustic": digests, "asr": spec, "asr_files": local}


def registration():
    inputs()
    return {
        "versions": {name: importlib.metadata.version(name) for name in PACKAGES},
        "machine": platform.machine(), "python": platform.python_version(),
        "block": CHUNK, "sources": sources(), "models": assets(),
        "fit_labels": sha(TRAIN), "held_labels": read(CONTRACT)["digests"]["sealed.json"],
        "requests": sha(REQUESTS), "choices": sha(CHOICES),
        "waves": sha(MANIFEST), "author_times": sha(ALIGNMENTS),
        "stages": list(STAGES), "conditions": list(CONDITIONS),
        "preprocessing": {
            "order": "hash_of_git_blob",
            "mono": "channel_mean_float32_soxr_16000_complete_80ms_ticks",
            "length": "total_duration_oriented_by_candidate_geometry",
            "pooling": "argument_mean_deviation_ending_and_following_relative_to_clip",
            "orientation": "candidate_role_differences_and_cross_argument_boundary_differences",
            "retrieval": "unique_minimum_word_edits_over_longer_length_le_0.4",
            "alignment_error": "retain_user_utterance_missing_arguments_zero_filled",
            "asr_word_scoring": "casefold_ascii_alnum_runs_drop_punctuation_no_synonym_or_number_mapping",
            "timing_dependency": "all_local_pools_inherit_word_boundaries_even_when_explicit_clock_weights_are_removed",
            "semantic_spans": "shared_author_referents_including_edit_baseline_no_selected_intent_available",
        },
        "additional_diagnostics": [
            "asr_text_edits_only_same_catalog_transform_crossfit_training",
            "actual_scripted_reply_accuracy_all_modes",
            "within_author_action_order_strata",
            "crossed_bootstrap_leave_one_cluster_out",
            "frozen_contender_contribution_exchange_within_pairs_timing_or_remaining_blocks",
            "postscore_intent_token_file_agreement_independent_of_prediction",
        ],
        "crossed_resampling": "https://arxiv.org/abs/0712.1111",
    }


def committed(path):
    relative = str(path.relative_to(ROOT))
    version = subprocess.run(
        ["git", "show", "HEAD:" + relative], cwd=ROOT, input=b"", capture_output=True, check=True, timeout=10,
    ).stdout
    if version != path.read_bytes():
        raise ValueError("Required registry or seal is not committed")


def verify():
    if read(LOCK) != registration():
        raise ValueError("Changed policy inputs, implementation or model assets")
    committed(LOCK)
    return sha(LOCK)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("freeze", "verify"))
    args = parser.parse_args()
    if args.operation == "freeze":
        if OUT.exists() or SEAL.exists() or SCORES.exists():
            raise ValueError("Experiment already started")
        save(LOCK, registration())
    else:
        verify()
    print(sha(LOCK), len(recordings()), len(read(LOCK)["sources"]))


if __name__ == "__main__":
    main()
