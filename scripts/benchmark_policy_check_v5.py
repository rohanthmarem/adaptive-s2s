from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import groupby
from pathlib import Path

import numpy as np
import soundfile as sf
from benchmark_policy_check import (
    cluster_effect,
    eligible,
    evaluate,
    load_experiment,
    pair_report,
    paired_ap,
    shuffle_report,
)
from benchmark_policy_planner import decisions, ranking
from policy_ami import CHECKPOINT
from policy_check_data import DATA, DEST, digest
from train_policy_check import ARTIFACT

from inkling_duplex.policy_check import contour

RESULTS = Path("experiments/policy/check_v5.json")


def screened(row, features, span):
    return row | {"voice": features if span.evidence == "good" else {}}


def replay(data, rows, planner, student, quantiles):
    from adaptive_s2s.causal_prosody import (
        HOP,
        RATE,
        CausalProsodyAnalyzer,
        extract_causal_frames,
    )

    for meeting, records in groupby(rows, key=lambda row: row["meeting"]):
        print(meeting, flush=True)
        with sf.SoundFile(data / "audio" / f"{meeting}.wav") as stream:
            if stream.channels != 1 or stream.samplerate != RATE:
                raise ValueError("Expected 16 kHz mono SBC recording")
            for row in records:
                stream.seek(row["start"] * HOP)
                count = (row["end"] - row["start"]) * HOP
                audio = stream.read(count, dtype="float32")
                if len(audio) != count:
                    raise ValueError("Truncated SBC unit")
                text = row["text"]
                span = CausalProsodyAnalyzer(student, quantiles).analyze(audio, text).spans[-1]
                frames = extract_causal_frames(audio)[0]
                ticks = student.predict_events(frames)["hidden"]
                unit = student.predict_unit_span(ticks, 0, len(ticks))
                fresh = contour(frames)
                guarded = screened(row, fresh, span)
                decision = planner.plan(text, frames, evidence=span.evidence)
                if planner.plan(text, frames, evidence="weak") != planner.plan(text, mode="text"):
                    raise ValueError("Weak evidence changed the recognized text plan")
                expected = planner.score(text) + planner.strength * planner.voice(guarded["voice"])
                if (decision.action == "answer_check") != (expected >= planner.threshold):
                    raise ValueError("Check planner differs from live evidence gate")
                yield row | {"voice": fresh}, guarded, span, unit["appeal"]


def report(args):
    import torch

    from adaptive_s2s.causal_prosody import load_causal_student

    torch.set_num_threads(1)
    planner, budget, rows, _, meta = load_experiment(args.data, args.model, "test")
    student, quantiles, fingerprint = load_causal_student(args.checkpoint)
    if (
        fingerprint
        != json.loads(Path("experiments/ranking/v5_ranking_metrics.json").read_text())["checkpoint_sha256"]
    ):
        raise ValueError("Use the original frozen v5 rank checkpoint")
    active = [row for row in rows if eligible(row)]
    with torch.inference_mode():
        fresh, guarded, spans, full_unit = zip(*replay(args.sbc, active, planner, student, quantiles))
    raw = evaluate(list(fresh), planner, budget)
    ev = evaluate(list(guarded), planner, budget)
    legacy = np.array([s.unit_probs.get("appeal", 0) for s in spans])
    full = np.array(full_unit)
    accepted = np.array([s.appeal_likely for s in spans])
    if not np.all(
        accepted == ((legacy >= quantiles.appeal_threshold) & np.array([s.evidence == "good" for s in spans]))
    ):
        raise ValueError("Unexpected v5 appeal threshold")
    return {
        "input_sha256": meta["sha256"],
        "policy_sha256": digest(args.model),
        "v5_sha256": fingerprint,
        "v5_assessments": dict(Counter(s.evidence for s in spans)),
        "v5_missing_probability": sum("appeal" not in s.unit_probs for s in spans),
        "v5_threshold": quantiles.appeal_threshold,
        "v5_speech_only": ranking(ev.y, legacy) | decisions(ev.y, legacy >= quantiles.appeal_threshold),
        "v5_same_full_unit": ranking(ev.y, full) | decisions(ev.y, full >= quantiles.appeal_threshold),
        "v5_appeal_likely": decisions(ev.y, accepted),
        "v5_terminal_rise": decisions(ev.y, np.array([s.terminal == "rise" for s in spans])),
        "raw_speech_only_vs_v5": paired_ap(active, ev.y, legacy, raw.voice),
        "raw_speech_only_vs_v5_full_unit": paired_ap(active, ev.y, full, raw.voice),
        "with_contour_gate": raw.metrics(),
        "with_both_gates": ev.metrics(),
        "both_gates_vs_text": cluster_effect(ev),
        "both_gates_paired": pair_report(ev, require_voice=False),
        "both_gates_shuffle": shuffle_report(ev),
    }


def main():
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
    print(result["v5_assessments"], result["both_gates_vs_text"])


if __name__ == "__main__":
    main()
