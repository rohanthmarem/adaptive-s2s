from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from policy_ami import DEST, donors, evaluation_rows, rebind, swap_groups
from policy_cases import planner_compounds, planner_controls
from policy_metrics import check_reply
from sklearn.metrics import average_precision_score, roc_auc_score
from train_policy_planner import ARTIFACT, BLOCKED

from inkling_duplex.policy import ReplyTurn, plan_reply
from inkling_duplex.policy_planner import (
    ReplyPlanner,
    planner_guard,
    tokens,
    voice_features,
)

HINTS = {"tentative", "mixed", "flexible", "clarify"}


def weighted_ap(y, scores, weights):
    order = np.argsort(-scores, kind="stable")
    ends = np.flatnonzero(np.r_[np.diff(scores[order]) != 0, True])
    cumulative = np.cumsum(weights[:, order], axis=1)[:, ends]
    hits = np.cumsum((weights * y)[:, order], axis=1)[:, ends]
    precision = np.divide(hits, cumulative, out=np.zeros_like(hits, dtype=float), where=cumulative > 0)
    relevant = np.diff(hits, axis=1, prepend=0)
    totals = relevant.sum(axis=1)
    return np.divide(
        (precision * relevant).sum(axis=1), totals, out=np.full(len(weights), np.nan), where=totals > 0
    )


def team_effect(y, text, fused, teams):
    keys, index = np.unique(teams, return_inverse=True)
    n = len(keys)
    sampled = np.random.default_rng(42).multinomial(n, np.full(n, 1 / n), size=5000)
    counts, inverse = np.unique(sampled, axis=0, return_inverse=True)
    weights = counts[:, index]
    delta = (weighted_ap(y, fused, weights) - weighted_ap(y, text, weights))[inverse.ravel()]
    return {
        "ap_delta": float(average_precision_score(y, fused) - average_precision_score(y, text)),
        "team_ci95": np.nanquantile(delta, [0.025, 0.975]).tolist(),
        "bootstrap_draws_with_positives": int(np.isfinite(delta).sum()),
        "per_team": {
            str(name): {
                "n": int((index == i).sum()),
                "positive": int(y[index == i].sum()),
                "ap_delta": float(
                    average_precision_score(y[index == i], fused[index == i])
                    - average_precision_score(y[index == i], text[index == i])
                )
                if y[index == i].any()
                else None,
            }
            for i, name in enumerate(keys)
        },
    }


def decisions(y, pred):
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(y.sum()) - tp
    tn = len(y) - tp - fp - fn
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "false_positive_rate": fp / (tn + fp) if tn + fp else None,
        "accuracy": (tp + tn) / len(y),
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
    }


def ranking(y, z):
    return {
        "ap": float(average_precision_score(y, z)) if y.any() else None,
        "auroc": float(roc_auc_score(y, z)) if 0 < y.sum() < len(y) else None,
    }


@dataclass
class Predictions:
    y: np.ndarray
    text: np.ndarray
    voice: np.ndarray
    fused: np.ndarray
    reliable: np.ndarray
    protected: np.ndarray
    manual: np.ndarray


def predict(rows, m):
    output = []
    for row in rows:
        text, cue = row["text"], row["cue"]
        bare = m.plan(text, cue, mode="none")
        first = m.plan(text, cue, mode="text")
        fused = m.plan(text, cue)
        turn = ReplyTurn.parse(text)
        constraint = planner_guard(turn, ())
        if bare != (constraint or turn.plan("plain")) or first != m.plan(text):
            raise ValueError("No-hint or missing-audio mismatch")
        guarded = constraint is not None
        voice = voice_features(text, cue)
        if (guarded and fused != bare) or (not voice and first != fused):
            raise ValueError("A missing cue or protected request changed a decision")
        z = BLOCKED if guarded else m.score(text)
        a = m.voice(voice) if voice else 0.0
        score = BLOCKED if guarded else m.score(text, cue)
        if (score >= m.threshold) != (fused.action in HINTS):
            raise ValueError("Score and runtime plan disagree")
        output.append(
            (row["target"], z, a, score, bool(voice), guarded, plan_reply(text, cue).action in HINTS)
        )
    return Predictions(*(np.array(values) for values in zip(*output, strict=True)))


def swapped(rows, m, p, *, exact_count=False, draws=512):
    groups = swap_groups(rows, exact_count=exact_count)
    if not groups:
        return {"n": 0}
    index = np.sort(np.concatenate(groups))
    rng = np.random.default_rng(42)
    y = p.y[index]
    if not 0 < y.sum() < len(y):
        return {"n": len(y), "positive": int(y.sum())}
    ap = []
    hits = []
    errors = []
    source = np.arange(len(rows))
    for draw in range(draws):
        for i, j in donors(groups, rng):
            source[i] = j
        z = p.text[index] + m.strength * p.voice[source[index]]
        z[p.protected[index]] = BLOCKED
        if draw == 0:
            for i, score in zip(index, z, strict=True):
                cue = rebind(rows[i]["text"], rows[source[i]])
                plan = m.plan(rows[i]["text"], cue)
                if (plan.action in HINTS) != (score >= m.threshold):
                    raise ValueError("Rebound audio and numeric swap disagree")
        ap.append(average_precision_score(y, z))
        hits.append(np.sum((z >= m.threshold) & (y == 1)))
        errors.append(np.sum((z >= m.threshold) & (y == 0)))
    aligned = p.fused[index]
    return {
        "n": len(index),
        "positive": int(y.sum()),
        "speakers": len({rows[i]["speaker"] for i in index}),
        "groups": len(groups),
        "draws": draws,
        "text": ranking(y, p.text[index]) | decisions(y, p.text[index] >= m.threshold),
        "aligned": ranking(y, aligned) | decisions(y, aligned >= m.threshold),
        "swapped_ap_mean": float(np.mean(ap)),
        "swapped_ap_p025_p975": np.quantile(ap, [0.025, 0.975]).tolist(),
        "swapped_tp_mean": float(np.mean(hits)),
        "swapped_fp_mean": float(np.mean(errors)),
        "swapped_at_least_aligned_fraction": float(
            np.mean(np.asarray(ap) >= average_precision_score(y, aligned))
        ),
    }


def identical_words(rows, p):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        if p.reliable[i]:
            groups[row["speaker"], tuple(tokens(row["text"]))].append(i)
    hits = []
    for ids in groups.values():
        pos = [i for i in ids if p.y[i]]
        neg = [i for i in ids if not p.y[i]]
        for a, b in zip(pos, neg):
            hits.append(float(p.voice[a] > p.voice[b]) + 0.5 * float(p.voice[a] == p.voice[b]))
    return {"disjoint_pairs": len(hits), "audio_rank_accuracy": float(np.mean(hits)) if hits else None}


def threshold_audit(pred, model):
    by_feature = defaultdict(list)
    for name, weight in model.voice.weights.items():
        by_feature[name.partition(":")[0]].append(weight)
    lower, upper = [
        model.strength * (model.voice.bias + sum(extreme(values) for values in by_feature.values()))
        for extreme in (min, max)
    ]
    possible = (
        ((pred.text + min(0.0, lower)) < model.threshold)
        & ((pred.text + max(0.0, upper)) >= model.threshold)
        & ~pred.protected
    )
    text, fused = pred.text >= model.threshold, pred.fused >= model.threshold
    if np.any((text != fused) & ~possible):
        raise ValueError("A decision changed outside the possible acoustic score range")
    return {
        "min_shift": lower,
        "max_shift": upper,
        "within_reach": int(possible.sum()),
        "within_reach_and_reliable": int((possible & pred.reliable).sum()),
        "true_added": int(np.sum(~text & fused & (pred.y == 1))),
        "true_removed": int(np.sum(text & ~fused & (pred.y == 1))),
        "false_added": int(np.sum(~text & fused & (pred.y == 0))),
        "false_removed": int(np.sum(text & ~fused & (pred.y == 0))),
    }


def benchmark(rows, m):
    p = predict(rows, m)
    y = p.y
    good = p.reliable
    return {
        "n": len(y),
        "labels": dict(Counter(r["annotation"] for r in rows)),
        "speakers": len({r["speaker"] for r in rows}),
        "meetings": len({r["meeting"] for r in rows}),
        "reliable": int(good.sum()),
        "protected": int(p.protected.sum()),
        "no_hint": decisions(y, np.zeros_like(y, dtype=bool)),
        "manual": decisions(y, p.manual),
        "text": ranking(y, p.text) | decisions(y, p.text >= m.threshold),
        "fused": ranking(y, p.fused) | decisions(y, p.fused >= m.threshold),
        "reliable_voice_alone": ranking(y[good], p.voice[good]),
        "reliable_text": ranking(y[good], p.text[good]),
        "reliable_fused": ranking(y[good], p.fused[good]),
        "fusion_minus_text": team_effect(y, p.text, p.fused, [r["team"] for r in rows]),
        "changed_from_text": int(np.sum((p.text >= m.threshold) != (p.fused >= m.threshold))),
        "threshold_audit": threshold_audit(p, m),
        "same_speaker_length_bucket": swapped(rows, m, p),
        "same_speaker_exact_length": swapped(rows, m, p, exact_count=True),
        "same_speaker_same_words": identical_words(rows, p),
    }


def conflicts(model, cases):
    guarded = changed = direct = passed = would_hint = 0
    before_text = before_fused = after_text = 0
    actions = Counter()
    for case in cases:
        text = case.text
        history = [s for _, s in case.history]
        cue = case.cue
        plan = model.plan(text, cue, history=history)
        turn = ReplyTurn.parse(text)
        initial = turn.protected(history)
        guarded += int(planner_guard(turn, history) is not None)
        before_text += int(initial is None and model.score(text) >= model.threshold)
        before_fused += int(initial is None and model.score(text, cue) >= model.threshold)
        after_text += int(model.plan(text, history=history, mode="text").action in HINTS)
        changed += int(plan != model.plan(text, history=history, mode="none"))
        would_hint += int(model.score(text, cue) >= model.threshold)
        actions[plan.action] += 1
        if plan.direct_reply:
            direct += 1
            passed += int(check_reply(case, plan.direct_reply))
    return {
        "n": len(cases),
        "protected": guarded,
        "changed": changed,
        "would_hint_without_guard": would_hint,
        "prefix_guard_only": {"text": before_text, "fused": before_fused},
        "text_hints": after_text,
        "actions": dict(actions),
        "direct": direct,
        "direct_passed": passed,
        "generation_required": len(cases) - direct,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEST)
    parser.add_argument("--planner", type=Path, default=ARTIFACT)
    parser.add_argument("--out", type=Path, default=Path("experiments/policy/planner_results.json"))
    args = parser.parse_args()
    inputs = json.loads((args.data / "ami_inputs.json").read_text())
    expected = json.loads(args.planner.read_text())["selection"]["train_sha256"]
    if inputs["train"]["sha256"] != expected:
        raise ValueError("Training observations differ from the fitted model")
    planner = ReplyPlanner.from_file(args.planner)
    complete, novel = evaluation_rows(args.data)
    report = {
        "planner_sha256": hashlib.sha256(args.planner.read_bytes()).hexdigest(),
        "checkpoint_sha256": inputs["checkpoint"],
        "test_sha256": inputs["test"]["sha256"],
        "target": ["UNC", "PART"],
        "negative": ["POS"],
        "primary_novel_exchange": benchmark(novel, planner),
        "secondary_all": benchmark(complete, planner),
        "controls": conflicts(planner, planner_controls()),
        "compound_regression": conflicts(planner, planner_compounds()),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
