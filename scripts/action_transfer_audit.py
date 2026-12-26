import json
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

import action_transfer_draft as draft
import action_transfer_readout as ro
import numpy as np
from action_transfer_icsi import digest
from action_transfer_stage import CACHE, atomic, audio_path, identifier


def speakers(spans, channels):
    actors = [set() for _ in range(channels)]
    for _, _, track, actor, act, _ in spans:
        if act in ("complete", "incomplete", "backchannel", "wait"):
            actors[track].add(actor)
    return [len(a) for a in actors]


def pair_indices(cases, safe, words=True, duration=True):
    baskets = defaultdict(lambda: [[], []])
    for index, (row, target) in enumerate(zip(cases, safe, strict=True)):
        if words and not row["word"]:
            continue
        key = (
            row["clip"],
            row["track"],
            row["actor"],
            row["word"] if words else None,
            row["duration"] // 80 if duration else None,
        )
        baskets[key][int(target)].append(index)
    return np.asarray(
        [(i, j) for no, yes in baskets.values() for i, j in zip(yes, no, strict=False)], np.int64
    ).reshape(-1, 2)


def pairs_summary(cases, safe, scores, words, duration):
    pairs = pair_indices(cases, safe, words, duration)
    result = {"pairs": len(pairs), "clips": len({cases[i]["clip"] for i in pairs[:, 0]}), "ranking": {}}
    for name, values in scores.items():
        difference = values[pairs[:, 0]] - values[pairs[:, 1]]
        result["ranking"][name] = ro.ratio(
            (difference > 0).sum() + 0.5 * (difference == 0).sum(), len(difference)
        )
    return result


def feature_cases(labels, indices, clip):
    spans = labels["spans"]
    recording_ms = labels["samples"] * 1000 // draft.RATE
    per_track = speakers(spans, labels["channels"])
    eligible = {}
    for a, b, track, actor, act, word in spans:
        _, data = draft.classify(spans, track, b + draft.SILENCE_MS, recording_ms)
        if data is not None:
            eligible[(track, b)] = act
    matched = {}
    cases = []
    for track, cut in indices:
        status, data = draft.classify(spans, track, cut, recording_ms)
        if status != "scored":
            raise ValueError("Readout identity mismatch")
        b = cut - data["gap"]
        key = (track, b)
        if key in matched:
            raise ValueError("Repeated ground truth anchor")
        matched[key] = data["act"]
        other_ongoing = any(x[2] != track and x[0] < cut <= x[1] and x[4] != "unlabeled" for x in spans)
        other_return = any(
            x[2] == track and x[3] != data["actor"] and x[4] != "unlabeled" and cut <= x[0] < cut + ro.HORIZON
            for x in spans
        )
        cases.append(
            data
            | {
                "clip": clip,
                "track": track,
                "cut": cut,
                "actors": per_track[track],
                "other_ongoing": other_ongoing,
                "other_return": other_return,
                "nominal": key in eligible,
            }
        )
    return cases, {
        "tracks": Counter(per_track),
        "eligible": Counter(eligible.values()),
        "observed_same_anchor": Counter(matched[k] for k in matched.keys() & eligible.keys()),
        "shifted_only": Counter(matched[k] for k in matched.keys() - eligible.keys()),
    }


def masks(cases):
    single = np.array([x["actors"] == 1 for x in cases])
    padded = np.array([x["cut"] < draft.WINDOW_MS + draft.SILENCE_MS for x in cases])
    competing = np.array([x["other_ongoing"] for x in cases])
    exact = np.array([abs(x["gap"] - draft.SILENCE_MS) <= 32 for x in cases])
    return {
        "single_annotated_speaker": single,
        "multiple_annotated_speakers": ~single,
        "uninterrupted_track_context": single & ~padded,
        "other_channel_active_at_decision": competing,
        "no_other_channel_activity": ~competing,
        "within_32_ms": exact,
        "same_track_other_actor_returns": np.array([x["other_return"] for x in cases]),
    }


def audit(part):
    collection = ro.decisions(part)
    report = json.loads((CACHE / "development.json").read_text())
    for field in ("decision_digest", "label_digest", "scored", "safe", "gates"):
        if collection.report[field] != report[part][field]:
            raise ValueError("Development summary mismatch")
    summary = defaultdict(Counter)
    cases = []
    for clip, (row, ids, selection) in enumerate(
        zip(collection.rows, collection.clip_ids, collection.selections, strict=True)
    ):
        labels = json.loads(audio_path(row).with_suffix(".labels").read_text())
        rows, counts = feature_cases(labels, ids[selection].tolist(), clip)
        cases.extend(rows)
        for name, tally in counts.items():
            summary[name].update(tally)
    if not np.array_equal(collection.safe, np.array([x["safe"] for x in cases])):
        raise ValueError("Diagnostic target mismatch")
    panels = {}
    scores = {}
    if part == "dev":
        path = ro.HEADS / "development.npz"
        if digest(path) != report["dev_scores_sha256"]:
            raise ValueError("Stale predictions")
        with np.load(path, allow_pickle=False) as f:
            if f["signature"].item() != collection.report["decision_digest"]:
                raise ValueError("Decision key mismatch")
            scores = {name: f[name] for name in report["metrics"] if name not in {"never", "always"}}
    for name, mask in masks(cases).items():
        target = collection.safe[mask]
        table = {
            "n": len(target),
            "safe": int(target.sum()),
            "roots": len(np.unique(collection.source[mask])),
            "metrics": {},
        }
        for arm, value in scores.items():
            selected = ro.launch(value[mask], report["metrics"][arm]["threshold"])
            result = ro.metrics(target, collection.act[mask], collection.reentry[mask], value[mask], selected)
            table["metrics"][arm] = {k: result[k] for k in ("auc", "coverage", "fpr", "false", "true")}
        panels[name] = table
    return {
        "summary": summary,
        "panels": panels,
        "paired": {
            name: pairs_summary(cases, collection.safe, scores, words, duration)
            for name, words, duration in (
                ("same_words", True, False),
                ("same_words_and_duration_bin", True, True),
                ("same_duration_bin", False, True),
            )
        },
    }


def run():
    result = {part: audit(part) for part in ("train", "dev")}
    result["utc"] = datetime.now(UTC).isoformat(timespec="seconds")
    result["source_sha256"] = digest(Path(__file__))
    result["report_sha256"] = digest(CACHE / "development.json")
    atomic(CACHE / "draft_audit.json", result)
    print(identifier(result))


if __name__ == "__main__":
    run()
