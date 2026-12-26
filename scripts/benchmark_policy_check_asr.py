from __future__ import annotations

import argparse
import json
from functools import cache
from itertools import groupby
from pathlib import Path

import numpy as np
import soundfile as sf
from policy_check_data import DATA, DEST, digest

RESULTS = Path("experiments/policy/check_asr.json")
ASR = "Xenova/wav2vec2-base-960h"
REVISION = "a19f851b3d42865797e410752b4c570c871e4825"
WEIGHTS = "cd5040c147381580ed73258143dd8e0c28e800a09e74ee42ee2b3e8cb4d760a3"
VOCAB = "4178db26b3c7570f6a47f14ac6a1c7b32950b8c2800fb097287e53776934f1c5"


@cache
def recognizer():
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download

    def artifact(name, fingerprint):
        path = Path(hf_hub_download(ASR, name, revision=REVISION, local_files_only=True))
        if digest(path) != fingerprint:
            raise ValueError(f"Wrong recognition artifact {name}")
        return path

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    path = artifact("onnx/model_quantized.onnx", WEIGHTS)
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    vocab = json.loads(artifact("vocab.json", VOCAB).read_text())
    return session, {v: k for k, v in vocab.items() if len(k) == 1}


def recognize(audio):
    if len(audio) < 400 or not np.any(audio):
        return ""
    session, vocab = recognizer()
    normalized = (audio - audio.mean()) / np.sqrt(audio.var() + 1e-7)
    scores = session.run(None, {"input_values": normalized[None]})[0][0]
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite ASR scores")
    characters = (vocab.get(i, "") for i, _ in groupby(scores.argmax(axis=1)))
    return " ".join("".join(characters).lower().replace("|", " ").split())


def pcm(path, intervals):
    with sf.SoundFile(path) as stream:
        if stream.channels != 1 or stream.samplerate != 16000 or stream.subtype != "PCM_16":
            raise ValueError("Expected a 16 kHz mono PCM16 recording")
        for start, end in intervals:
            stream.seek(start * 320)
            count = (end - start) * 320
            audio = stream.read(count, dtype="float32")
            if count <= 0 or len(audio) != count:
                raise ValueError("Invalid audio boundaries")
            yield audio


def transcripts(args, rows):
    import onnxruntime as ort

    config = {"weights": WEIGHTS, "vocab": VOCAB, "onnxruntime": ort.__version__, "decoder": "greedy_v1"}
    return decode_recordings(args, rows, "ctc", config, recognize)


def decode_recordings(args, rows, folder, config, decode):
    root = args.data / folder
    root.mkdir(exist_ok=True)
    result, fingerprints = {}, {}
    for meeting, members in groupby(rows, key=lambda row: row["meeting"]):
        records = list(members)
        path = args.sbc / "audio" / f"{meeting}.wav"
        intervals = [[r["start"], r["end"]] for r in records]
        metadata = config | {"intervals": intervals, "pcm": digest(path)}
        target = root / f"{meeting}.json"
        if target.exists():
            artifact = json.loads(target.read_text())
            if artifact["source"] != metadata:
                raise ValueError(f"Incompatible cached recognition {target}")
            words = artifact["words"]
        else:
            words = [decode(audio) for audio in pcm(path, intervals)]
            temporary = target.with_suffix(".tmp")
            temporary.write_text(json.dumps({"source": metadata, "words": words}, sort_keys=True) + "\n")
            temporary.replace(target)
        fingerprints[meeting] = digest(target)
        for row, text in zip(records, words, strict=True):
            result[row["key"]] = text
        print(meeting, len(result), flush=True)
    return result, fingerprints


def condition(rows, decoded):
    from benchmark_policy_check import eligible
    from rapidfuzz.distance import Levenshtein

    from inkling_duplex.policy_planner import tokens

    if set(decoded) != {row["key"] for row in rows}:
        raise ValueError("Mismatched ASR and recording keys")
    utterances = []
    count = errors = 0
    for row in rows:
        text = decoded[row["key"]]
        expected, heard = tokens(row["text"]), tokens(text)
        count += len(expected)
        errors += Levenshtein.distance(expected, heard)
        utterances.append(
            row
            | {
                "text": text,
                "voice": {},
                "active": bool(heard) and eligible({"text": text}),
                "recognized": bool(heard),
                "exact": heard == expected,
                "protected_reference": not eligible(row),
            }
        )
    return utterances, {
        "reference_words": count,
        "word_errors": errors,
        "wer": errors / count,
        "exact": sum(row["exact"] for row in utterances),
        "blank": sum(not row["recognized"] for row in utterances),
        "blocked": sum(row["recognized"] and not row["active"] for row in utterances),
    }


def restore_abstentions(rows, ev):
    from benchmark_policy_check import Evaluation
    from train_policy_planner import BLOCKED

    active = np.array([row["active"] for row in rows])
    index = np.flatnonzero(active)
    if [rows[i]["key"] for i in index] != [row["key"] for row in ev.rows]:
        raise ValueError("Active ASR decisions have drifted out of order")
    words = np.full(len(rows), BLOCKED)
    voice = np.zeros(len(rows))
    words[index] = ev.words
    voice[index] = ev.voice
    restored = rows.copy()
    for i, row in zip(index, ev.rows, strict=True):
        restored[i] = row
    return Evaluation(restored, np.array([r["target"] for r in rows]), words, voice, ev.threshold, ev.budget)


def report(args):
    from collections import Counter

    import torch
    from benchmark_policy_check import (
        cluster_effect,
        evaluate,
        load_experiment,
        pair_report,
        shuffle_report,
    )
    from benchmark_policy_check_v5 import replay

    from adaptive_s2s.causal_prosody import load_causal_student

    torch.set_num_threads(1)
    planner, budget, rows, _, meta = load_experiment(args.data, args.model, "test")
    decoded, fingerprints = transcripts(args, rows)
    recognizer.cache_clear()
    conditioned, stats = condition(rows, decoded)
    active = [row for row in conditioned if row["active"]]
    student, quantiles, fingerprint = load_causal_student(args.checkpoint)
    frozen = json.loads(Path("experiments/ranking/v5_ranking_metrics.json").read_text())
    if fingerprint != frozen["checkpoint_sha256"]:
        raise ValueError("Use the original frozen v5 rank checkpoint")
    with torch.inference_mode():
        fresh, screened, spans, _ = zip(*replay(args.sbc, active, planner, student, quantiles))
    ungated = evaluate(list(fresh), planner, budget)
    ev = evaluate(list(screened), planner, budget)
    all_units = restore_abstentions(conditioned, ev)
    masked = np.array([r["protected_reference"] for r in conditioned])
    mistakes = np.array([not r["exact"] for r in ev.rows])
    text_only = all_units.words >= ev.threshold
    combined = all_units.fused >= ev.threshold
    total = all_units.metrics()
    total.pop("voice")
    return {
        "inputs_sha256": meta["sha256"],
        "policy_sha256": digest(args.model),
        "v5_sha256": fingerprint,
        "asr_model": ASR,
        "asr_revision": REVISION,
        "transcript_cache_sha256": fingerprints,
        "asr": stats,
        "all_with_abstentions": total,
        "all_paired_effect": cluster_effect(all_units),
        "protected_reference": {
            "n": int(masked.sum()),
            "lost_to_recognition": sum(row["protected_reference"] and row["active"] for row in conditioned),
            "text_hints": int(text_only[masked].sum()),
            "fused_hints": int(combined[masked].sum()),
            "added_by_audio": int((~text_only[masked] & combined[masked]).sum()),
        },
        "eligible": ev.metrics(),
        "eligible_v5_evidence": dict(Counter(span.evidence for span in spans)),
        "without_v5_evidence": ungated.metrics(),
        "eligible_weak_mismatches": 0,
        "eligible_same_speaker_same_asr_word_count": shuffle_report(ev),
        "eligible_same_speaker_same_asr_words": pair_report(ev, require_voice=False),
        "eligible_with_errors": ev.subset(mistakes).metrics(),
        "eligible_without_errors": ev.subset(~mistakes).metrics(),
    }


def main():
    from policy_ami import CHECKPOINT
    from train_policy_check import ARTIFACT

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEST)
    parser.add_argument("--sbc", type=Path, default=DATA)
    parser.add_argument("--model", type=Path, default=ARTIFACT)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()
    result = report(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(result["asr"], result["all_paired_effect"], result["protected_reference"])


if __name__ == "__main__":
    main()
