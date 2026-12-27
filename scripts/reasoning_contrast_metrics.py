from __future__ import annotations

import json
from collections import Counter, defaultdict

import numpy as np

from scripts.reasoning_contrast_events import collect
from scripts.reasoning_contrast_policy import MARGIN, attribute, choose_slot
from scripts.reasoning_contrast_score import (
    CONTEXT_SCORES,
    EXPERIMENT,
    INVENTORY,
    LOCK,
    SPEC,
    WEIGHTS,
    by_team,
    digest,
    frame_path,
    line,
    predictions,
    save,
    sha,
    tracked,
    trials,
    verify,
)
from scripts.reasoning_contrast_source import SECRET

READOUT = EXPERIMENT / "contrast_results.json"
ARMS = ("text", "duration", "timing", "stats", "ticks", "joint")


def ratio(a, b):
    return round(float(a / b), 6) if b else None


def ranks(a, b):
    return (a > b).astype(float) + 0.5 * (a == b)


def summary(values):
    return {
        "n": len(values),
        "wins": int((values == 1).sum()),
        "ties": int((values == 0.5).sum()),
        "credit": ratio(values.sum(), len(values)),
    }


def difference(delta, clusters):
    keys, codes = np.unique(clusters, return_inverse=True)
    n = len(delta)
    g = len(keys)
    if g < 2:
        return {"n": n, "clusters": g}
    total = np.bincount(codes, weights=delta)
    size = np.bincount(codes)
    estimates = (total.sum() - total) / (n - size)
    se = np.sqrt(g / (g - 1) * np.sum((total - size * delta.mean()) ** 2)) / n
    null = np.array([0.0])
    for x in total:
        null = np.concatenate((null + x, null - x))
    return {
        "n": n,
        "clusters": g,
        "delta": round(float(delta.mean()), 6),
        "interval95": np.round(
            delta.mean() + np.array([-1, 1]) * 1.96 * se, 6
        ).tolist(),
        "drop_one": np.round([estimates.min(), estimates.max()], 6).tolist(),
        "improved": int((total > 0).sum()),
        "worse": int((total < 0).sum()),
        "sign_flip_p": ratio(np.sum(np.abs(null) >= abs(delta.sum())), len(null)),
    }


def triple_scores(values, phrases, threshold):
    decisions = np.array(
        [
            [
                0
                if (action := attribute(text, score, threshold)) is None
                else 1
                if action.action == "attribute"
                else -1
                for score in row
            ]
            for row, text in zip(values, phrases)
        ]
    )
    correct = decisions == np.array([1, -1, -1])
    positives = (decisions == 1).sum(axis=1)
    negatives = (decisions == -1).sum(axis=1)
    return {
        "correct": int(correct.sum()),
        "answered": int(np.count_nonzero(decisions)),
        "false_compatible": int((decisions[:, 1] == 1).sum()),
        "false_new": int((decisions[:, 2] == 1).sum()),
        "contrast_hit": int(correct[:, 0].sum()),
        "strict_pair": int(correct[:, :2].all(axis=1).sum()),
        "strict_triple": int(correct.all(axis=1).sum()),
        "shuffled_expected_strict_pairs": round(
            float((positives * negatives / 6).sum()), 6
        ),
    }


def report_context(groups, arms):
    who, items = zip(*groups)
    entries = [groups[k] for k in groups]
    phrases = [v["Alternative"][0]["phrase"] for v in entries]
    available = np.array(
        [all(r[0]["pitch"] is not None for r in v.values()) for v in entries]
    )
    data = {
        k: np.array(
            [
                [v[c][1][k] for c in ("Alternative", "NoAlternative", "New")]
                for v in entries
            ]
        )
        for k in arms
    }
    sound = data.pop("sound_contribution")
    swap = data["joint"] - sound + sound[:, [1, 0, 2]]
    effects = {k: ranks(v[:, 0], v[:, 1]) for k, v in data.items()}
    effects["sound_swapped_timing_fixed"] = ranks(swap[:, 0], swap[:, 1])
    if not np.all(effects["text"] == 0.5):
        raise ValueError("Matched text is distinguishable")
    output = {
        "triples": len(groups),
        "speakers": len(set(who)),
        "targets": len(set(items)),
        "shuffled_expected_rank": 0.5,
        "context_rank": {k: summary(v) for k, v in effects.items()},
        "all_pitch_measured": {k: summary(v[available]) for k, v in effects.items()},
        "new_rank": {k: summary(ranks(v[:, 0], v[:, 2])) for k, v in data.items()},
        "joint_minus_duration": {
            name: difference(effects["joint"] - effects["duration"], ids)
            for name, ids in (("speaker", who), ("item", items))
        },
        "joint_minus_text": {
            name: difference(effects["joint"] - 0.5, ids)
            for name, ids in (("speaker", who), ("item", items))
        },
        "reply": {
            k: {
                name: triple_scores(v, phrases, threshold)
                for name, threshold in [("default", 0.0), ("selective", MARGIN)]
            }
            for k, v in data.items()
        },
    }
    return output


def contexts():
    inventory = json.loads(INVENTORY.read_text())
    if digest(SECRET) != inventory["trials"]["answers"]:
        raise ValueError("Changed answer bank")
    truth = json.loads(SECRET.read_text())
    scores = json.loads(CONTEXT_SCORES.read_text())
    groups = defaultdict(lambda: defaultdict(dict))
    seen_speakers, seen_words = set(), set()
    rows = trials()
    if set(scores) != {r["id"] for r in rows if r["part"] != "fit"} or set(truth) != {
        r["id"] for r in rows
    }:
        raise ValueError("Missing context prediction or answer")
    for r in rows:
        speaker, item, label = truth[r["id"]]
        if r["part"] == "fit":
            seen_speakers.add(speaker)
            seen_words.update(v.casefold() for v in r["phrase"])
        else:
            groups[r["part"]][speaker, item][label] = r, scores[r["id"]]
    for part, group in groups.items():
        for (speaker, _), entries in group.items():
            if (
                len(entries) != 3
                or len({tuple(v[0]["phrase"]) for v in entries.values()}) != 1
            ):
                raise ValueError("Unmatched target")
            if part == "test" and (
                speaker in seen_speakers
                or any(
                    w.casefold() in seen_words
                    for w in entries["Alternative"][0]["phrase"]
                )
            ):
                raise ValueError("Exposure in double holdout")
    arms = sorted(next(iter(scores.values())))
    return {part: report_context(data, arms) for part, data in groups.items()}


def resolve(archive, events):
    names = archive["names"].astype(str).tolist()
    expected = {sha(k): k for k in events.tokens}
    if len(names) != len(events.tokens) or set(names) != set(expected):
        raise ValueError("Incomplete or duplicate word join")
    arms = archive["arms"].tolist()
    matrix = archive["values"]
    if matrix.shape != (len(names), len(arms)) or len(set(arms)) != len(arms):
        raise ValueError("Invalid prediction layout")
    if not np.isfinite(matrix[:, [arms.index(k) for k in ARMS]]).all():
        raise ValueError("Nonfinite prediction")
    return {expected[v]: i for i, v in enumerate(names)}, {
        name: matrix[:, j] for j, name in enumerate(arms)
    }


def repair_pair(scores, first, second):
    results = {k: ranks(v[first], v[second]) for k, v in scores.items() if k in ARMS}
    sound = scores["sound_contribution"]
    adjustment = sound[second] - sound[first]
    results["sound_swapped_timing_fixed"] = ranks(
        scores["joint"][first] + adjustment, scores["joint"][second] - adjustment
    )
    return results


def pair_panel(teams, pairs, matched=True):
    results = defaultdict(list)
    clusters = []
    actors = []
    sensitivity = defaultdict(list)
    for team, (events, indices, scores) in teams.items():
        keys = pairs(events)
        left = [indices[a] for a, _ in keys]
        right = [indices[b] for _, b in keys]
        clusters.extend([team] * len(keys))
        actors.extend([events.tokens[a].speaker for a, _ in keys])
        for k, v in repair_pair(scores, left, right).items():
            results[k].extend(v)
        selected = np.isfinite(
            scores["early_ticks"][left] + scores["early_ticks"][right]
        )
        for arm in ("ticks", "stats"):
            for prefix in ("early_", "", "late_"):
                v = scores[prefix + arm]
                sensitivity[prefix + arm].extend(
                    ranks(v[left][selected], v[right][selected])
                )
    scores = {k: np.array(v) for k, v in results.items()}
    if matched and not np.all(scores["text"] == 0.5):
        raise ValueError("Text leakage between matched tokens")
    return {
        "rank": {k: summary(v) for k, v in scores.items()},
        "interior_jitter": {k: summary(np.array(v)) for k, v in sensitivity.items()},
        "team_credits": {
            team: {
                k: summary(v[np.array(clusters) == team])["credit"]
                for k, v in scores.items()
            }
            for team in teams
        },
        "ticks_minus_timing": difference(scores["ticks"] - scores["timing"], clusters),
        "ticks_minus_text": difference(scores["ticks"] - scores["text"], clusters),
        "joint_minus_timing": difference(scores["joint"] - scores["timing"], clusters),
        "speakers": len(set(actors)),
        "shuffled_expected_rank": 0.5,
    }


def reply_choices(teams):
    choices = []
    for events, indices, scores in teams.values():
        for change in events.changes:
            if change.anchor is None:
                continue
            pair = [change.focus, change.anchor]
            if change.later:
                pair.reverse()
            words = [events.tokens[k].lexical for k in pair]
            positions = [indices[k] for k in pair]
            choices.append(
                (words, int(change.later), {k: scores[k][positions] for k in ARMS})
            )
    out = {}
    for arm in ARMS:
        correct = wrong = tied = both = nonfinal = 0
        for words, gold, scores in choices:
            values = scores[arm]
            prompt = choose_slot(words, values)
            other = choose_slot(words[::-1], values[::-1])
            if (prompt is None) != (other is None) or (
                prompt and prompt.focus + other.focus != 1
            ):
                raise ValueError("Order-sensitive reply")
            if prompt is None:
                tied += 1
            elif prompt.focus == gold:
                correct += 1
            else:
                wrong += 1
            forced = choose_slot(words, values, threshold=min(values) - 1, gap=0)
            reversed_forced = choose_slot(
                words[::-1], values[::-1], threshold=min(values) - 1, gap=0
            )
            hit = bool(
                forced
                and reversed_forced
                and forced.focus == gold
                and reversed_forced.focus == 1 - gold
            )
            both += int(hit)
            nonfinal += int(hit and gold == 0)
        out[arm] = {
            "strict_forced": both,
            "nonfinal_correct": nonfinal,
            "selective_correct": correct,
            "selective_wrong": wrong,
            "abstain": tied,
        }
    return {
        "n": len(choices),
        "always_last_correct": sum(g for _, g, _ in choices),
        "arms": out,
    }


def safety(teams, gates):
    split = defaultdict(list)
    for events, indices, scores in teams.values():
        pools = {
            "changed": [v.focus for v in events.changes],
            "repeat": sorted(events.repeats),
            "ordinary": events.clean,
        }
        for label, ids in pools.items():
            split[label].append(
                np.stack([scores[arm][[indices[k] for k in ids]] for arm in ARMS])
            )
    values = {k: np.column_stack(parts) for k, parts in split.items()}
    rates = {}
    for j, arm in enumerate(ARMS):
        thresholds = [0.0, MARGIN, *gates[arm]]
        rates[arm] = {
            k: [int((matrix[j] > t).sum()) for t in thresholds]
            for k, matrix in values.items()
        }
    return {
        "denominators": {k: v.shape[1] for k, v in values.items()},
        "triggers": rates,
        "gates": ["positive", "ln4", "train_p95", "train_p99", "train_p999"],
    }


def spontaneous(lock):
    sessions = by_team()
    teams = {}
    for team, meta in lock["held_ami"].items():
        if digest(predictions(team)) != meta["sha256"]:
            raise ValueError("AMI prediction drift")
        for meeting in sessions[team]:
            if lock["ami_clocks"][meeting["meeting"]] != digest(
                frame_path(meeting["meeting"])
            ):
                raise ValueError("AMI clock drift")
        events = collect(sessions[team])
        with np.load(predictions(team), allow_pickle=False) as archive:
            teams[team] = events, *resolve(archive, events)
    counts = sum((e.counts for e, _, _ in teams.values()), Counter())
    return {
        "inventory": dict(counts),
        "same_word": pair_panel(
            teams, lambda e: [(a, b[0]) for a, b in e.matches("uniform")]
        ),
        "same_duration_bin": pair_panel(
            teams, lambda e: [(a, b[0]) for a, b in e.matches("duration_bin")]
        ),
        "literal_single_substitution": pair_panel(
            teams,
            lambda e: [
                (a, b[0])
                for a, b in e.matches("uniform")
                if a in {v.focus for v in e.changes if v.exact}
            ],
        ),
        "slot": pair_panel(
            teams,
            lambda e: [(c.focus, c.anchor) for c in e.changes if c.anchor is not None],
            False,
        ),
        "ask": reply_choices(teams),
        "safety": safety(teams, lock["ami_fit"]["gates"]),
    }


def evaluate():
    verify()
    tracked(LOCK)
    lock = json.loads(LOCK.read_text())
    if (
        digest(SPEC) != lock["protocol"]
        or digest(CONTEXT_SCORES) != lock["held_context"]
        or digest(WEIGHTS) != lock["trained"]
    ):
        raise ValueError("Prediction lock mismatch")
    result = {
        "lock_sha256": digest(LOCK),
        "prosodylab": contexts(),
        "ami": spontaneous(lock),
    }
    save(READOUT, result)
    print(
        line(
            {
                "results": digest(READOUT),
                "test": result["prosodylab"]["test"]["context_rank"],
                "ami": result["ami"]["same_word"]["rank"],
            }
        ),
        end="",
    )
