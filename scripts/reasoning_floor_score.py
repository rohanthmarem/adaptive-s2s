from __future__ import annotations

from collections import Counter, defaultdict
from itertools import product
from zipfile import ZipFile

import numpy as np
from benchmark_reasoning_floor import BUNDLE, LOCK, SCORES, SPEC_SHA, donors
from reasoning_floor_context import Timeline
from reasoning_floor_data import (
    ARCHIVE,
    EXPERIMENT,
    FEEDBACK,
    VOCAB,
    candidates,
    digest,
    ordered,
    save,
    words,
)
from reasoning_floor_labels import ACTIONS, Label, consequences, labels
from reasoning_floor_model import ARMS, cross_entropy

TRUTH = np.dtype(
    [
        ("y", "i1"),
        ("code", "i1"),
        ("linked", "?"),
        ("question", "?"),
        ("further", "?"),
        ("quiet", "?"),
    ]
)
RESULTS = EXPERIMENT / "reasoning_floor_results.json"


def join(meta):
    if len(meta) != 5304 or len(set(meta["id"])) != len(meta):
        raise ValueError("Prediction membership is incomplete")
    out = np.empty(len(meta), TRUTH)
    n = 0
    with ZipFile(ARCHIVE) as archive:
        for row in ordered():
            if row["part"] != "evaluation":
                continue
            items = words(archive, row, Counter())
            timeline = Timeline(items)
            acts = labels(archive, row, released=True)
            for ix, event in candidates(items, row["samples"], Counter()):
                w = meta[n]
                observation = timeline.at(event)
                start, end = event.span
                if not (
                    w["id"].decode() == event.opaque
                    and w["speaker"] == event.speaker
                    and w["word"] == event.text
                    and w["team"] == row["team"]
                    and w["overlap"] == observation.overlap
                    and w["ticks"] == (end - start) // 4
                    and w["official"] == (row["split"] == "validation")
                ):
                    raise ValueError("Changed inputs or reordered gold join")
                lab = acts.get(event.key, Label(0, "", False))
                quiet, further, _ = consequences(items, ix)
                out[n] = (lab.role, lab.code, lab.linked, lab.question, further, quiet)
                n += 1
    if n != len(meta):
        raise ValueError("Incomplete reference join")
    return out


def count(mask):
    return int(np.count_nonzero(mask))


def rate(a, b):
    return round(float(a) / b, 6) if b else None


def act(p, threshold=0.75):
    return np.where(p.max(1) >= threshold, p.argmax(1), 3)


def utility(y, pred):
    return np.where(pred == 3, 0, np.where(pred == y, 1, -3))


def score_actions(y, pred):
    selected = pred != 3
    good = (pred == y) & selected
    return {
        "n": len(y),
        "routed": count(selected),
        "right": count(good),
        "wrong": count(selected & ~good),
        "precision": rate(count(good), count(selected)),
        "coverage": rate(count(selected), len(y)),
        "utility_per100": round(float(100 * utility(y, pred).mean()), 5)
        if len(y)
        else None,
    }


def confusion(y, pred):
    return np.bincount(4 * y.astype(int) + pred, minlength=16).reshape(4, 4).tolist()


def exposure(gold, pred):
    y = gold["y"]
    return {
        "passive_calls": count(pred == 0),
        "passive_on_further_content": count((pred == 0) & gold["further"]),
        "wait_calls": count(pred == 1),
        "wait_on_further_content": count((pred == 1) & gold["further"]),
        "ack_calls": count(pred == 2),
        "ack_on_linked_assess": count((pred == 2) & (y == 2) & gold["linked"]),
        "ack_on_backchannel": count((pred == 2) & (y == 0)),
        "calls_on_defer": count((pred != 3) & (y == 3)),
        "calls_on_question": count((pred != 3) & gold["question"]),
    }


def fixed_budget(p, meta):
    confidence = p[:, :3].max(1)
    call = p[:, :3].argmax(1)
    chosen = np.full(len(meta), 3)
    for team in np.unique(meta["team"]):
        idx = np.flatnonzero(meta["team"] == team)
        order = np.lexsort((meta["id"][idx], -confidence[idx]))
        keep = idx[order[: len(idx) // 5]]
        chosen[keep] = call[keep]
    return chosen


def comparison(groups, delta):
    values = {
        str(key): float(delta[groups == key].mean() * 100) for key in np.unique(groups)
    }
    d = np.array(list(values.values()))
    draws = np.array(list(product((-1, 1), repeat=len(d))))
    p = rate(count(draws @ d >= d.sum() - 1e-9), len(draws))
    loo = (d.sum() - d) / (len(d) - 1)
    return {
        "teams": len(d),
        "mean_utility_difference_per100": round(float(d.mean()), 6),
        "by_team_per100": {k: round(v, 6) for k, v in values.items()},
        "positive_teams": count(d > 0),
        "sign_flips": len(draws),
        "one_sided_p": p,
        "leave_one_team_out_min_max": [
            round(float(lo), 6) for lo in (loo.min(), loo.max())
        ],
        "utility_improved": count(delta > 0),
        "utility_lost": count(delta < 0),
    }


def contrast(y, arms, meta):
    groups = defaultdict(lambda: [[], []])
    for i, r in enumerate(meta):
        if y[i] in (0, 2):
            key = tuple(r[k] for k in ("speaker", "word", "ticks", "overlap"))
            groups[key][int(y[i] == 2)].append(i)
    pairs = []
    for a, b in groups.values():
        a.sort(key=lambda i: meta["id"][i])
        b.sort(key=lambda i: meta["id"][i])
        pairs.extend(zip(a, b, strict=False))
    if not pairs:
        return {"pairs": 0}
    if len({i for pair in pairs for i in pair}) != 2 * len(pairs):
        raise ValueError("Reused a contrast endpoint")
    left, right = np.asarray(pairs).T
    result = {}
    for name, p in arms.items():
        diff = np.log(p[:, 0].clip(min=1e-12)) - np.log(p[:, 2].clip(min=1e-12))
        margin = diff[left] - diff[right]
        arg = p.argmax(1)
        actions = act(p)
        result[name] = {
            "rank_correct": count(margin > 1e-6),
            "ties": count(np.abs(margin) <= 1e-6),
            "both_argmax_correct": count((arg[left] == 0) & (arg[right] == 2)),
            "both_routed_correct": count((actions[left] == 0) & (actions[right] == 2)),
        }
    return {
        "pairs": len(pairs),
        "speakers": len(set(meta["speaker"][left])),
        "teams": len(set(meta["team"][left])),
        "arms": result,
    }


def summary(meta, gold, arms, *, detailed=False):
    y = gold["y"]
    result = {"n": len(y), "arms": {}}
    if detailed:
        result.update(
            role_counts=np.bincount(y, minlength=4).tolist(),
            speech_events={
                "further_content": count(gold["further"]),
                "linked_assessments": count((y == 2) & gold["linked"]),
                "questions": count(gold["question"]),
                "no_further_word_160ms": count(gold["quiet"]),
                "by_role_further_content": np.bincount(
                    y[gold["further"]], minlength=4
                ).tolist(),
            },
        )
    for name, p in arms.items():
        actions = act(p)
        metrics = score_actions(y, actions)
        if detailed:
            metrics.update(
                log_loss=round(float(cross_entropy(p, y)), 6),
                accuracy=rate(count(p.argmax(1) == y), len(y)),
                matrix=confusion(y, actions),
                consequences=exposure(gold, actions),
                top20=score_actions(y, fixed_budget(p, meta)),
                sensitivity={str(t): score_actions(y, act(p, t)) for t in (0.67, 0.90)},
            )
        result["arms"][name] = metrics
    return result


def score(lock):
    if (
        lock["protocol_sha256"] != SPEC_SHA
        or digest(SCORES) != lock["predictions_sha256"]
    ):
        raise ValueError("Unbound evaluation predictions")
    with np.load(SCORES, allow_pickle=False) as f:
        meta, p, shuffled, source = [
            f[k] for k in ("meta", "probabilities", "shuffled", "source")
        ]
    if p.shape != (5304, len(ARMS), 4) or not np.array_equal(source, donors(meta)):
        raise ValueError("Misaligned input or permutation")
    arms = {key: p[:, i] for i, key in enumerate(ARMS)}
    for values in [*arms.values(), shuffled]:
        if (
            np.any(values < 0)
            or not np.isfinite(values).all()
            or not np.allclose(values.sum(1), 1)
        ):
            raise ValueError("Invalid probabilities")
    affected = source != np.arange(len(meta))
    feedback = np.isin(meta["word"], sorted(FEEDBACK))
    teams = meta["team"][feedback]
    if (
        count(feedback) != 4220
        or len(np.unique(teams)) != 7
        or len(np.unique(meta["speaker"])) != 28
    ):
        raise ValueError("Wrong population")
    with np.load(BUNDLE, allow_pickle=False) as f:
        counts = f["tally"]
        major = f["base_rates"]
    mode = np.array([int(np.argmax(t if t.sum() else major)) for t in counts])
    lexical = mode[[VOCAB.index(w) for w in meta["word"]]]
    gold = join(meta)
    y = gold["y"]
    main = act(arms["fused"])
    base = act(arms["context"])
    diff = utility(y, main) - utility(y, base)
    primary = comparison(teams, diff[feedback])
    primary["passes_registration"] = bool(
        primary["mean_utility_difference_per100"] > 0 and primary["one_sided_p"] <= 0.05
    )
    primary["different_routes"] = count(feedback & (main != base))
    primary["reversals_by_true_role"] = {
        name: confusion(base[feedback & (y == i)], main[feedback & (y == i)])
        for i, name in enumerate(ACTIONS)
    }
    masks = {
        "feedback": feedback,
        "all": np.ones(len(meta), bool),
        "starter": ~feedback,
        "feedback_no_overlap": feedback & ~meta["overlap"],
        "feedback_overlapping": feedback & meta["overlap"],
        "feedback_changed_donor": feedback & affected,
        "feedback_changed_donor_no_overlap": feedback & affected & ~meta["overlap"],
        "feedback_quiet160": feedback & gold["quiet"],
        "feedback_official": feedback & meta["official"],
        "feedback_additional": feedback & ~meta["official"],
        "yeah": meta["word"] == "yeah",
        "okay": meta["word"] == "okay",
    }
    subgroups = {}
    for name, mask in masks.items():
        group = (
            arms
            if name in ("all", "feedback")
            else {
                k: arms[k]
                for k in ("context", "raw", "guided", "fused", "context160", "fused160")
            }
        )
        if "donor" in name:
            group = group | {"shuffled": shuffled}
        subgroups[name] = summary(
            meta[mask],
            gold[mask],
            {k: v[mask] for k, v in group.items()},
            detailed=name in ("all", "feedback"),
        )
    secondary = {}
    contrasts = (
        ("fused", "raw"),
        ("guided", "raw"),
        ("raw", "context"),
        ("guided", "context"),
        ("fused160", "context160"),
        ("fused", "context160"),
    )
    for a, b in contrasts:
        gain = utility(y, act(arms[a])) - utility(y, act(arms[b]))
        secondary[a + "_minus_" + b] = comparison(teams, gain[feedback])

    def contrasts_for(mask):
        return contrast(y[mask], {k: v[mask] for k, v in arms.items()}, meta[mask])

    identity = feedback & affected
    shuffled_gain = utility(y, main) - utility(y, act(shuffled))
    secondary["fused_minus_swapped_on_matched_rows"] = comparison(
        meta["team"][identity], shuffled_gain[identity]
    )
    result = {
        "inputs": {
            "protocol_sha256": SPEC_SHA,
            "lock_sha256": digest(LOCK),
            "predictions_sha256": digest(SCORES),
        },
        "primary": primary,
        "diagnostic_contrasts": secondary,
        "matrix_rows": "human_role",
        "matrix_columns": "provisional_route",
        "matrix_order": list(ACTIONS),
        "codes_all": {str(k): int(v) for k, v in Counter(gold["code"]).items()},
        "vocabulary_baseline_feedback": score_actions(y[feedback], lexical[feedback]),
        "no_action_feedback": score_actions(y[feedback], np.full(count(feedback), 3)),
        "panels": subgroups,
        "matched_pairs": {
            "feedback": contrasts_for(feedback),
            "feedback_no_overlap": contrasts_for(feedback & ~meta["overlap"]),
        },
        "latency_us": lock["serial_replay_us_excludes_encoder_and_io"],
        "limits": [
            "target_roles_are_manual_assessment_backchannel_stall_and_fragment",
            "subsequent_content_is_observed_not_an_intervention",
            "timing_and_lexicon_are_oracle",
            "context160_and_fused160_observe_an_extra_160ms",
            "seven_team_held_readout",
            "no_claim_of_assent_or_permission_to_speak",
        ],
    }
    save(RESULTS, result)
    print(primary)
    print(
        {name: subgroups["feedback"]["arms"][name]["utility_per100"] for name in ARMS}
    )
