from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from benchmark_policy_planner import decisions, ranking, weighted_ap
from policy_ami import donors, templates
from policy_cases import planner_compounds, planner_controls
from policy_check_data import DATA, DEST, digest, read_split, recording
from policy_metrics import check_reply
from sklearn.metrics import average_precision_score
from train_policy_check import ARTIFACT

from inkling_duplex.policy import ReplyTurn
from inkling_duplex.policy_check import CheckPlanner, contour, question_form
from inkling_duplex.policy_planner import planner_guard

RESULTS = Path("experiments/policy/check_results.json")


def load_experiment(out, artifact, split):
    if split not in ("validation", "test", "other"):
        raise ValueError("Only unseen SBC partitions can be evaluated")
    planner = CheckPlanner.from_file(artifact)
    selection = json.loads(artifact.read_text())["selection"]
    train, fitting = read_split(out, "train")
    rows, evaluation = read_split(out, split)
    if selection["train_sha256"] != fitting["sha256"]:
        raise ValueError("Planner and train data differ")
    known = set().union(*(item["speakers"] for item in fitting["entries"]))
    if any(not known.isdisjoint(item["speakers"]) for item in evaluation["entries"]):
        raise ValueError("Overlapping evaluation speakers")
    seen = set().union(*(templates(r["text"]) for r in train))
    return planner, selection["budget_cutoffs"]["text"], rows, seen, evaluation


def aligned(rows, data, out):
    current = None
    for row in rows:
        if current != row["meeting"]:
            current = row["meeting"]
            frames, _ = recording(data, out, row["split"], current)
        yield frames[row["start"] : row["end"]]


def eligible(row):
    return planner_guard(ReplyTurn.parse(row["text"]), ()) is None


@dataclass(frozen=True)
class Evaluation:
    rows: list[dict]
    y: np.ndarray
    words: np.ndarray
    voice: np.ndarray
    threshold: float
    budget: float

    @property
    def fused(self):
        return self.words + self.voice

    def subset(self, mask):
        return Evaluation(
            [r for i, r in enumerate(self.rows) if mask[i]],
            self.y[mask],
            self.words[mask],
            self.voice[mask],
            self.threshold,
            self.budget,
        )

    def metrics(self):
        return {
            "n": len(self.y),
            "positive": int(self.y.sum()),
            "usable_audio": sum(bool(row["voice"]) for row in self.rows),
            "text": ranking(self.y, self.words) | decisions(self.y, self.words >= self.threshold),
            "text_at_same_train_budget": decisions(self.y, self.words >= self.budget),
            "voice": ranking(self.y, self.voice),
            "fused": ranking(self.y, self.fused) | decisions(self.y, self.fused >= self.threshold),
            "changed_actions": int(np.sum((self.words >= self.threshold) != (self.fused >= self.threshold))),
        }


def evaluate(rows, planner, budget):
    return Evaluation(
        rows,
        np.array([r["target"] for r in rows]),
        np.array([planner.score(r["text"]) for r in rows]),
        np.array([planner.strength * planner.voice(r["voice"]) for r in rows]),
        planner.threshold,
        budget,
    )


def cluster_effect(evaluation, draws=2000):
    return paired_ap(evaluation.rows, evaluation.y, evaluation.words, evaluation.fused, draws=draws)


def paired_ap(rows, y, text, fused, *, draws=2000):
    teams, idx = np.unique([row["team"] for row in rows], return_inverse=True)
    k = len(teams)
    if k < 2:
        draws = 0
    counts = np.random.default_rng(42).multinomial(k, np.full(k, 1 / k), size=draws)
    deltas = []
    for start in range(0, draws, 32):
        weights = counts[start : start + 32, idx]
        deltas.extend(weighted_ap(y, fused, weights) - weighted_ap(y, text, weights))
    per_team = [
        float(average_precision_score(y[mask], fused[mask]) - average_precision_score(y[mask], text[mask]))
        for team in range(k)
        if np.any(y[(mask := idx == team)])
    ]
    return {
        "groups": k,
        "groups_with_positives": len(per_team),
        "groups_improved": sum(delta > 0 for delta in per_team),
        "bootstrap_draws": int(np.isfinite(deltas).sum()),
        "ap_delta": float(average_precision_score(y, fused) - average_precision_score(y, text)),
        "group_ci95": np.nanquantile(deltas, [0.025, 0.975]).tolist() if draws else None,
    }


def same_words(rows, *, require_voice):
    groups = defaultdict(lambda: ([], []))
    for i, row in enumerate(rows):
        if require_voice and not row["voice"]:
            continue
        groups[row["speaker"], row["text"]][row["target"]].append(i)
    return [(a, b) for no, yes in groups.values() for a, b in zip(yes, no)]


def pair_report(evaluation, *, require_voice):
    pairs = same_words(evaluation.rows, require_voice=require_voice)
    if not pairs:
        return {"pairs": 0}
    yes, no = np.array(pairs).T
    if not np.array_equal(evaluation.words[yes], evaluation.words[no]):
        raise ValueError("Mismatched lexical pair")
    z = evaluation.fused
    score = (z[yes] > z[no]) + 0.5 * (z[yes] == z[no])
    a, b = z[yes] >= evaluation.threshold, z[no] >= evaluation.threshold
    return {
        "pairs": len(pairs),
        "groups": len({evaluation.rows[i]["team"] for i in yes}),
        "text_rank_accuracy": 0.5,
        "fused_rank_accuracy": float(score.mean()),
        "swapped_rank_accuracy": float(1 - score.mean()),
        "right_action_only_on_marked": int((a & ~b).sum()),
        "wrong_action_only_on_unmarked": int((~a & b).sum()),
        "both": int((a & b).sum()),
        "neither": int((~a & ~b).sum()),
    }


def shuffle_report(evaluation, draws=256, *, match_duration=False):
    buckets = defaultdict(list)
    for i, row in enumerate(evaluation.rows):
        if row["voice"]:
            key = (row["speaker"], len(row["text"].split()))
            if match_duration:
                key += (math.floor(row["voice"]["duration"] / math.log(1.2)),)
            buckets[key].append(i)
    groups = [np.array(v) for v in buckets.values() if len(v) > 1]
    if not groups:
        return {"n": 0}
    indices = np.concatenate(groups)
    y = evaluation.y[indices]
    if y.sum() == 0 or y.sum() == len(y):
        return {"n": len(y), "positive": int(y.sum())}
    rng = np.random.default_rng(42)
    source = np.arange(len(evaluation.y))
    results = []
    for _ in range(draws):
        for i, j in donors(groups, rng):
            source[i] = j
        z = evaluation.words[indices] + evaluation.voice[source[indices]]
        active = z >= evaluation.threshold
        results.append((average_precision_score(y, z), active[y == 1].sum(), active[y == 0].sum()))
    observed = evaluation.fused[indices]
    ap = float(average_precision_score(y, observed))
    null = np.array(results)
    return {
        "n": len(indices),
        "positive": int(y.sum()),
        "draws": draws,
        "text_ap": float(average_precision_score(y, evaluation.words[indices])),
        "aligned": {"ap": ap} | decisions(y, observed >= evaluation.threshold),
        "shuffled_mean": dict(zip(("ap", "tp", "fp"), null.mean(axis=0).tolist(), strict=True)),
        "shuffled_ap_interval95": np.quantile(null[:, 0], [0.025, 0.975]).tolist(),
        "draws_match_or_exceed_aligned": int(np.sum(null[:, 0] >= ap)),
    }


def audit_runtime(evaluation, planner, frames):
    early = np.zeros(len(evaluation.y))
    for i, (row, segment) in enumerate(zip(evaluation.rows, frames, strict=True)):
        text = row["text"]
        reference = planner.plan(text, mode="text")
        if planner.plan(text, segment, evidence="weak") != reference or planner.plan(text) != reference:
            raise ValueError("Weak or missing audio changed the text plan")
        if contour(segment) != row["voice"]:
            raise ValueError("Cached input differs from the raw contour")
        predicted = planner.plan(text, segment)
        if (predicted.action == "answer_check") != (
            evaluation.words[i] + evaluation.voice[i] >= planner.threshold
        ):
            raise ValueError("Runtime plan disagrees with the benchmark")
        if not row["voice"] and predicted != reference:
            raise ValueError("Abstained voice branch changed the text plan")
        early[i] = planner.score(text, segment[:-5])
    return {
        "decisions_checked": len(evaluation.y),
        "weak_or_missing_differences": 0,
        "end_100ms_early": ranking(evaluation.y, early) | decisions(evaluation.y, early >= planner.threshold),
    }


def content_controls(planner, strongest):
    results = {}
    for name, cases in (("controls", planner_controls()), ("compounds", planner_compounds())):
        direct = 0
        for case in cases:
            history = [t for _, t in case.history]
            actual = planner.plan(case.text, strongest, history=history)
            expected = planner.plan(case.text, history=history, mode="none")
            if actual != expected or actual.action == "answer_check":
                raise ValueError(f"Overrode instruction in {case.example_id}")
            if actual.direct_reply:
                if not check_reply(case, actual.direct_reply):
                    raise ValueError(f"Invalid automatic answer {case.example_id}")
                direct += 1
        results[name] = {
            "tested": len(cases),
            "changed": 0,
            "direct_pass": direct,
            "generation_pending": len(cases) - direct,
        }
    return results


def benchmark(data, out, artifact, split):
    planner, budget, rows, seen, meta = load_experiment(out, artifact, split)
    active = [r for r in rows if eligible(r)]
    ev = evaluate(active, planner, budget)
    novel = np.array([seen.isdisjoint(templates(r["text"])) for r in active])
    implicit = np.array([not question_form(r["text"]) for r in active])
    strongest = next(aligned([active[int(np.argmax(ev.voice))]], data, out))
    return {
        "inputs_sha256": meta["sha256"],
        "meetings": len(meta["entries"]),
        "total_rows": len(rows),
        "protected_rows": len(rows) - len(active),
        "eligible": ev.metrics(),
        "novel_templates": ev.subset(novel).metrics(),
        "no_question_opener": ev.subset(implicit).metrics(),
        "novel_without_question_opener": ev.subset(novel & implicit).metrics(),
        "paired_effect": cluster_effect(ev),
        "same_speaker_same_words": pair_report(ev, require_voice=False),
        "same_speaker_same_words_usable": pair_report(ev, require_voice=True),
        "same_speaker_same_word_count": shuffle_report(ev),
        "runtime": audit_runtime(ev, planner, aligned(active, data, out)),
        "content": content_controls(planner, strongest),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sbc", type=Path, default=DATA)
    parser.add_argument("--data", type=Path, default=DEST)
    parser.add_argument("--model", type=Path, default=ARTIFACT)
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()
    result = {"model_sha256": digest(args.model)}
    for split in ("other", "test"):
        metrics = benchmark(args.sbc, args.data, args.model, split)
        result[split] = metrics
        print(split, metrics["eligible"], metrics["paired_effect"], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, allow_nan=False, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
