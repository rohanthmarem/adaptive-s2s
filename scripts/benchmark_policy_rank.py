from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from train_policy import clustered_delta

from inkling_duplex.policy import plan_reply
from inkling_duplex.policy_acoustics import V5_STRONG_HESITATION

LABELS = Path("experiments/ranking/astra_ami_sbc_rankings.json")
REFERENCE = LABELS.with_name("v5_ranking_metrics.json")
AUDIT = LABELS.with_name("cross_teacher_audit_test60.json")
CACHE = Path("out/ranking_dataset/v4_features_cache_v3.pt")
PROPOSAL = ("Should we meet after lunch?",)
AGREEMENT = "After lunch works."
INTENSITY = {"accept": 0, "brief": 0, "plain": 0, "mixed": 1, "flexible": 1, "clarify": 2}


def speaker(row):
    if row["speaker"] in ("SBC044_s0", "SBC059_s0"):
        return "sbc:SBC_0151"
    return f"{row['corpus']}:{row['speaker']}"


def partitions(pairs):
    owners, meetings, ids, spans = {}, {}, set(), set()
    for row in pairs:
        split = row["split"]
        identity = speaker(row)
        meeting = (row["corpus"], row["meeting"])
        if owners.setdefault(identity, split) != split or meetings.setdefault(meeting, split) != split:
            raise ValueError("Speaker or meeting crosses the split")
        if row["pair_id"] in ids:
            raise ValueError("Duplicate pair")
        ids.add(row["pair_id"])
        for span in row["spans"]:
            key = (*meeting, *span)
            if key in spans and split != "train":
                raise ValueError("Reused validation or test turn")
            spans.add(key)
    return {split: [r for r in pairs if r["split"] == split] for split in ("validation", "test")}


def load_scores(splits, cache_path, reference):
    import torch
    from train_v5_ranking import _side_tensors, predict_pair_scores, score_predictions

    from adaptive_s2s.causal_prosody import load_causal_student

    torch.set_num_threads(1)
    model, q, sha = load_causal_student(Path(reference["checkpoint"]))
    if sha != reference["checkpoint_sha256"]:
        raise ValueError("Expected the published v5 checkpoint")
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    if cache["v4_fingerprint"] != reference["metadata"]["frozen_v4_fingerprint"]:
        raise ValueError("Expected the frozen v4 features used to fit v5")
    by_id = {r["pair_id"]: r for r in cache["records"]}
    if len(by_id) != len(cache["records"]):
        raise ValueError("Duplicate cached pair")
    data = {}
    for name, rows in splits.items():
        records = [by_id[r["pair_id"]] for r in rows]
        for row, cached in zip(rows, records, strict=True):
            if any(cached[k] != row[k] for k in ("corpus", "meeting", "speaker", "spans", "split")):
                raise ValueError("Ranking features do not match the source turn")
        a, b = predict_pair_scores(model, _side_tensors(records, "a"), _side_tensors(records, "b"))
        if name == "test":
            expected = reference["comparisons"]["all_test"]["v5_audio_with_baseline"]
            if score_predictions(rows, a - b) != expected:
                raise ValueError("Frozen v5 rank replay failed to reproduce the published baseline")
        data[name] = 1.0 / (1.0 + np.exp(-np.stack([a, b], axis=1)))
    return data, q


def response_levels(probabilities, q):
    from adaptive_s2s.causal_prosody import SpanCue, format_cue_suffix

    levels = np.empty((len(probabilities), 2, 2), dtype=int)
    for i, pair in enumerate(probabilities):
        for j, (hesitation, urgency) in enumerate(pair):
            span = SpanCue(
                1,
                3,
                "flat",
                "usual",
                "stable",
                "good",
                ranking_active=True,
                hesitation_score=float(hesitation),
                urgency_score=float(urgency),
                hesitation_likely=bool(hesitation >= q.ranking_hesitation_high_thr),
                urgency_likely=bool(urgency >= q.ranking_urgency_high_thr),
            )
            suffix = format_cue_suffix(AGREEMENT, [span])
            for arm, candidate in enumerate((None, span)):
                plan = plan_reply(AGREEMENT, suffix, history=PROPOSAL, span=candidate)
                levels[i, j, arm] = INTENSITY[plan.action]
                if bool(plan.direct_reply) != (plan.action == "clarify"):
                    raise ValueError("Unexpected direct reply")
            for text, expected in (("Hold off for now.", "hold"), ("Definitely keep Friday.", "confirm")):
                plan = plan_reply(text, format_cue_suffix(text, [span]), history=PROPOSAL, span=span)
                if plan.action != expected or plan.direct_reply:
                    raise ValueError("A ranked cue overrode explicit intent")
    return levels[:, :, 0], levels[:, :, 1]


def ordering(levels, y):
    return (1 + np.sign(levels[:, 0] - levels[:, 1]) * y) / 2


def arm_summary(levels, y):
    hits = ordering(levels, y)
    asks = levels == 2
    more = np.where(y == 1, asks[:, 0], asks[:, 1])
    less = np.where(y == 1, asks[:, 1], asks[:, 0])
    return {
        "pair_accuracy_half_for_ties": float(hits.mean()),
        "correct": int(np.sum(hits == 1)),
        "tied": int(np.sum(hits == 0.5)),
        "wrong": int(np.sum(hits == 0)),
        "ask_more_hesitant": int(more.sum()),
        "ask_less_hesitant": int(less.sum()),
        "more_hesitant_share_of_asks": float(more.sum() / asks.sum()) if asks.any() else None,
        "ask_rate": float(asks.mean()),
    }


def compare(rows, base, ranked, labels):
    y = np.array([{"A": 1, "B": -1}.get(label, 0) for label in labels])
    keep = y != 0
    if not keep.any():
        return {"n": 0}
    speakers = np.array([speaker(row) for row in rows])[keep]
    y, base, ranked = y[keep], base[keep], ranked[keep]
    binary, binary_ranked = (base == 2).astype(int), (ranked == 2).astype(int)
    direct, direct_ranked = ordering(binary, y), ordering(binary_ranked, y)
    missing = plan_reply(AGREEMENT, history=PROPOSAL)
    if missing.direct_reply:
        raise ValueError("Missing evidence prompted a direct question")
    return {
        "n": len(y),
        "speakers": len(set(speakers)),
        "tag_only": arm_summary(base, y),
        "ranked": arm_summary(ranked, y),
        "swapped": arm_summary(ranked[:, ::-1], y),
        "missing": arm_summary(np.full_like(ranked, INTENSITY[missing.action]), y),
        "delta": clustered_delta(ordering(ranked, y) - ordering(base, y), speakers),
        "automatic_question_only": {
            "tag_only": float(direct.mean()),
            "ranked": float(direct_ranked.mean()),
            "delta": clustered_delta(direct_ranked - direct, speakers),
        },
    }


def rates(rows, base, ranked):
    sbc = np.array([r["corpus"] == "sbc" for r in rows])
    annotations = np.array([r["sbc_labels"] for r in rows if r["corpus"] == "sbc"])
    any_cue = np.any(annotations[:, :, 1:] > 0, axis=2)
    out = {"turns": int(any_cue.size), "with_event": int(any_cue.sum())}
    for name, levels in (("tag_only", base), ("ranked", ranked)):
        asked = levels[sbc] == 2
        out[name] = {"asks": int(asked.sum()), "with_event": int((any_cue & asked).sum())}
    return out


def evaluate(rows, scores, quantiles, audit):
    base, ranked = response_levels(scores, quantiles)
    result = {
        "pairs": len(rows),
        "speakers": len({speaker(r) for r in rows}),
        "trials_per_explicit_control": int(base.size),
        "explicit_control_overrides": 0,
        "sbc_annotated_filler_inhale_lengthening_cutoff_or_appeal": rates(rows, base, ranked),
        "astra": compare(rows, base, ranked, [r["hesitation"] for r in rows]),
    }
    if audit:
        neon = [audit.get(r["pair_id"], {}).get("hesitation") for r in rows]
        result["neon_subset"] = compare(rows, base, ranked, neon)
    return result


def stress(texts):
    texts = sorted({" ".join(text.split()) for text in texts if text.strip()})
    out = {"distinct_transcripts": len(texts)}
    for name, history in (("without_history", ()), ("artificial_proposal", PROPOSAL)):
        direct = Counter()
        for text in texts:
            suffix = json.dumps(text) + " hesitation=high tone=fearful evidence=good"
            plan = plan_reply(text, suffix, history=history)
            if plan.direct_reply:
                direct[plan.action] += 1
        out[name] = {"automatic": sum(direct.values()), "by_action": dict(direct)}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--fdb", type=Path, default=Path("data/fdb"))
    parser.add_argument("--out", type=Path, default=Path("out/policy"))
    args = parser.parse_args()
    labels = json.loads(LABELS.read_text())
    splits = partitions(labels["pairs"])
    reference = json.loads(REFERENCE.read_text())
    audit = {r["pair_id"]: r["neon"] for r in json.loads(AUDIT.read_text())["pairs"]}
    if not audit.keys() <= {r["pair_id"] for r in splits["test"]}:
        raise ValueError("Expected a test-only second teacher audit")
    data, q = load_scores(splits, args.cache, reference)
    threshold = round(float(np.percentile(data["validation"][:, :, 0], 85)), 5)
    if threshold != V5_STRONG_HESITATION:
        raise ValueError("Policy threshold is not the validation 85th percentile")
    report = {
        "label_type": labels["label_type"],
        "model_sha256": reference["checkpoint_sha256"],
        "labels_sha256": hashlib.sha256(LABELS.read_bytes()).hexdigest(),
        "training_reused_spans": sum(
            count > 1
            for count in Counter(
                (r["corpus"], r["meeting"], *span)
                for r in labels["pairs"]
                if r["split"] == "train"
                for span in r["spans"]
            ).values()
        ),
        "condition": {"history": list(PROPOSAL), "transcript": AGREEMENT, "assumed_evidence": "good"},
        "levels": INTENSITY,
        "hesitation_cutoffs": [q.ranking_hesitation_high_thr, threshold],
        "urgency_cutoff": q.ranking_urgency_high_thr,
        "validation": evaluate(splits["validation"], data["validation"], q, {}),
        "test": evaluate(splits["test"], data["test"], q, audit),
        "forced_high_stress": {"test_transcripts": stress(t for r in splits["test"] for t in r["texts"])},
    }
    metadata = sorted(args.fdb.rglob("metadata.json"))
    if metadata:
        report["forced_high_stress"]["fdb_current_turn"] = stress(
            json.loads(path.read_text()).get("current_turn_text", "") for path in metadata
        )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "ranking.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print("frozen v5 baseline reproduced", reference["comparisons"]["all_test"]["v5_audio_with_baseline"])
    for split in ("validation", "test"):
        print(split, report[split]["astra"]["delta"])
    print(report["forced_high_stress"])


if __name__ == "__main__":
    main()
