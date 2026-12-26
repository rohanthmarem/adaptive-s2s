import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from e2v_features import V5, datasets, digest, read_turn
from e2v_study import bootstrap, contrast
from train_causal_v4 import _load_audio_16k

from adaptive_s2s.affect_runtime import AffectRuntime
from adaptive_s2s.causal_prosody import CausalProsodyAnalyzer, load_causal_student

AFFECT_FIELDS = {"tone", "valence", "arousal", "valence_bin", "arousal_bin", "affect_probs"}


def preserved(turn):
    return {
        "evidence": turn.evidence,
        "ranking": turn.ranking_logits,
        "spans": [{k: v for k, v in asdict(s).items() if k not in AFFECT_FIELDS} for s in turn.spans],
    }


def observed(row, turn):
    span = turn.spans[-1] if turn.spans else None
    out = {k: row[k] for k in ("id", "corpus", "path", "speaker", "fold", "sentence_code", "unseen_sentence",
                              "text", "label", "modal_human_label", "modal_human_prob", "human_agree_acted")}
    out["source"] = "main_unseen_test" if row["fold"] == -1 else "development"
    return out | dict(cue_suffix=turn.formatted, compact_attrs=span.to_compact_str() if span else "evidence=missing",
                      pred_tone=span.tone if span else "", evidence=turn.evidence, valence=span.valence if span else 0.0,
                      arousal=span.arousal if span else 0.0, affect_probs=span.affect_probs if span else {},
                      hesitation_score=round(turn.hesitation_score, 4))


def compare(results):
    ref = next(iter(results.values()))
    summary = {}
    for label, subset, field in (
        ("cremad", [r["corpus"] == "cremad" for r in ref], "label"),
        ("ravdess", [r["corpus"] == "ravdess" for r in ref], "label"),
        ("cremad_agreed", [r["corpus"] == "cremad" and r["modal_human_label"] == r["label"]
                            and r["human_agree_acted"] >= 0.5 for r in ref], "label"),
        ("cremad_listener", [r["corpus"] == "cremad" and r["modal_human_prob"] > 0.5 for r in ref], "modal_human_label"),
    ):
        if not any(subset):
            continue
        rows = [r for i, r in enumerate(ref) if subset[i]]
        hits = {}
        for name, records in results.items():
            hit = [r["pred_tone"] == r[field] for r in records]
            hits[name] = np.array(hit, float)[subset]
        report, draws = bootstrap(rows, hits)
        for name, records in results.items():
            active = [r for i, r in enumerate(records) if subset[i]]
            entry = report["models"][name]
            entry["abstained"] = sum(not r["pred_tone"] for r in active)
            entry["good_evidence"] = sum(r["evidence"] == "good" for r in active)
            neutral = [r for r in active if r[field] == "neutral"]
            emotional = [r for r in active if r[field] != "neutral"]
            if neutral:
                entry["neutral_false_positive"] = sum(r["pred_tone"] not in ("", "neutral") for r in neutral) / len(neutral)
                entry["neutral_n"] = len(neutral)
            if emotional:
                entry["nonneutral_recall"] = sum(r["pred_tone"] == r[field] for r in emotional) / len(emotional)
            if name != "v5":
                contrast(report, draws, name, "v5")
        summary[label] = report
    return summary


@torch.inference_mode()
def replay(args):
    model, q, fingerprint = load_causal_student(V5)
    analyzers = {"v5": CausalProsodyAnalyzer(student=model, quantiles=q)}
    versions = {"v5": fingerprint}
    for name, path in args.model:
        if name in analyzers or not name.isidentifier():
            raise ValueError("Require a distinct model identifier")
        path = Path(path)
        analyzers[name] = CausalProsodyAnalyzer(student=model, quantiles=q, affect=AffectRuntime.load(path))
        versions[name] = digest(path) if path.is_file() else {k: digest(path / k) for k in ("ticks.onnx", "readout.pt")}
    clips, pairs, _ = datasets()
    split = "test" if args.test else "validation"
    rows = [r for r in clips if r["split"] == split]
    results = {name: [] for name in analyzers}
    all_turns = []
    times = {name: [] for name in analyzers}
    args.out.mkdir(exist_ok=True, parents=True)
    if not args.ranking_only:
        all_turns.extend((row, row["text"], None) for row in rows)
    if args.ranking or args.ranking_only:
        for pair in pairs:
            if pair["split"] == split:
                for text, span in zip(pair["texts"], pair["spans"], strict=True):
                    all_turns.append((None, text, (pair["corpus"], pair["meeting"], *span)))
    changed = {name: 0 for name in analyzers}
    seen = 0
    for row, text, key in all_turns[:args.limit]:
        wave = _load_audio_16k(Path(row["path"])) if row else read_turn(key)
        for name, analyzer in analyzers.items():
            analyzer.reset()
            start = time.perf_counter_ns()
            turn = analyzer.analyze(wave, text)
            times[name].append((time.perf_counter_ns() - start) / 1e6)
            if name == "v5":
                locked = preserved(turn)
            elif locked != preserved(turn):
                changed[name] += 1
            if row:
                results[name].append(observed(row, turn))
        seen += 1
        if seen % 200 == 0:
            print(split, seen, len(all_turns), flush=True)
    report = {
        "versions": versions, "split": split, "turns": seen, "affect_turns": len(results["v5"]),
        "other_head_changes": changed,
        "batch_replay_ms_p50_p95": {k: np.percentile(v, (50, 95)).tolist() for k, v in times.items()},
        "summaries": compare(results),
    }
    for name, records in results.items():
        if not records:
            continue
        directory = args.out / name
        directory.mkdir(exist_ok=True, parents=True)
        target = directory / f"{split}_cues.jsonl"
        target.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in records))
    tag = f"{split}_ranking" if args.ranking_only else split
    (args.out / f"{tag}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Preservation mismatches", changed, flush=True)
    for label, entry in report["summaries"].items():
        print(label, {n: round(d["accuracy"], 4) for n, d in entry["models"].items()}, flush=True)
    if any(changed.values()):
        raise RuntimeError("Non-affect predictions changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", nargs=2, action="append", metavar=("NAME", "CHECKPOINT"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--ranking", action="store_true")
    parser.add_argument("--ranking-only", action="store_true")
    torch.set_num_threads(1)
    replay(parser.parse_args())
