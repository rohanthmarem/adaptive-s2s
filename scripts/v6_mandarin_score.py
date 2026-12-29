from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.special import log_softmax

from adaptive_s2s.causal_prosody import AFFECT_LABELS
from scripts import v6_mandarin_readout as run
from scripts import v6_mcae_score as ratings
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed

study = run.study
CFG = study.SPEC["evaluation"]
HERE = Path("scripts/v6_mandarin_score.py")
PAIR = {"both_correct", "pair_assignment", "pair_reversed"}
LABELS = ("angry", "disgusted", "fearful", "happy", "neutral", "sad", "calm", "surprised")


def recode(raw):
    if tuple(AFFECT_LABELS) != LABELS or raw.shape[-1:] != (8,) or not np.isfinite(raw).all():
        raise ValueError("Changed affect label order or scores")
    x = raw.astype(np.float64)
    x[..., 4] = np.logaddexp(x[..., 4], x[..., 6])
    return log_softmax(x[..., [0, 1, 2, 3, 4, 5, 7]], axis=-1)


def validate(votes, pairs, x):
    if (
        votes.ndim != 2
        or votes.shape[1] != 7
        or votes.dtype.kind != "f"
        or not len(votes)
        or not np.isfinite(votes).all()
        or (votes < 0).any()
        or not np.allclose(votes.sum(1), 1.0, rtol=0, atol=1e-10)
        or pairs.ndim != 2
        or pairs.shape[1] != 4
        or pairs.dtype.kind not in "iu"
        or not len(pairs)
        or x.shape != (3, 8, len(votes), 8)
        or x.dtype != np.float32
    ):
        raise ValueError("Invalid listener panel or prediction shape")
    i, j, y, z = pairs.T
    if (
        pairs.min() < 0
        or j.max() >= len(votes)
        or y.max() >= 7
        or z.max() >= 7
        or (i >= j).any()
        or (y == z).any()
        or len(np.unique(i.astype(np.int64) * len(votes) + j)) != len(i)
        or (votes[i, y] <= 0.5).any()
        or (votes[j, z] <= 0.5).any()
    ):
        raise ValueError("Invalid same-speaker contrast")


def measure(votes, pairs, x):
    validate(votes, pairs, x)
    lp = recode(x)
    guess = lp.argmax(-1)
    majority = votes.max(-1) > 0.5
    correct = np.where(majority, guess == votes.argmax(1), np.nan)
    i, j, y, z = pairs.T
    assignment = (lp[..., i, y] - lp[..., i, z]) + (lp[..., j, z] - lp[..., j, y])
    return {
        "vote_ce": -(lp * votes).sum(-1).mean(1),
        "expected_correct": votes[np.arange(len(votes)), guess].mean(1),
        "majority": correct.mean(1),
        "both_correct": ((guess[..., i] == y) & (guess[..., j] == z)).mean(1),
        "pair_reversed": ((guess[..., i] == z) & (guess[..., j] == y)).mean(1),
        "pair_assignment": (assignment > 0).mean(1),
    }


def effect(a, b, design):
    if (
        a.shape != b.shape
        or a.shape != (3, len(design.actor))
        or not np.array_equal(np.isnan(a), np.isnan(b))
    ):
        raise ValueError("Unpaired observations")
    delta = a - b
    return design.effect(delta.mean(0)) | {"seeds": [design.mean(seed) for seed in delta]}


def passed(evidence):
    bounds = CFG["gate"]
    row = evidence["vote_ce"]
    return bool(
        row["delta"] <= -bounds["gain"]
        and row["ci"][1] < bounds["upper"]
        and row["crossed_ci"][1] < bounds["crossed_upper"]
        and row["sign_p"] <= bounds["sign_p_max"]
        and len(row["seeds"]) == bounds["required_seeds"]
        and all(x < 0 for x in row["seeds"])
        and evidence[bounds["no_loss"]]["delta"] >= 0
    )


def panel():
    meta = study.SPEC["dataset"]
    names = study.data.manifest()[0]
    counts, census = ratings.census()
    prior = committed(study.data.AUDIT)
    keys = [study.data.parse(n) for n in names]
    if (
        len(counts) != meta["screened"]
        or len(keys) != meta["included"]
        or any(census[k] != prior[k] for k in census)
        or meta["ratings"] != ratings.N
        or prior["class_order"] != ratings.LABELS
        or ratings.selection(names, counts)
        != {k: prior[k] for k in ("paper", "code", "intersection")}
    ):
        raise ValueError("Different Mandarin ballot population")
    votes = np.asarray([counts[n] for n in names], np.float64) / meta["ratings"]
    pairs = ratings.pair_design(keys, votes)
    if (
        len(pairs) != meta["pairs"]
        or (votes.max(1) > 0.5).sum() != meta["eligible"]
        or int(np.rint(votes * ratings.N).sum()) != prior["released_ballots"]
    ):
        raise ValueError("Changed listener denominator")
    return keys, votes, pairs


def designs(keys, pairs):
    actors = np.asarray([k.actor for k in keys])
    lines = np.asarray([k.sentence for k in keys])
    first, second = pairs.T[:2]
    if not np.array_equal(actors[first], actors[second]) or not np.array_equal(
        lines[first], lines[second]
    ):
        raise ValueError("Unmatched actor or text")
    items = ratings.Design(actors, lines, CFG["draws"], CFG["seed"])
    paired = ratings.Design(actors[first], lines[first], CFG["draws"], CFG["seed"])
    return {k: paired if k in PAIR else items for k in CFG["metrics"]}


def first_turn(votes, scores, part):
    rounds = part["rounds"]
    actors = part["actors"]
    if (
        rounds.shape != (8, len(votes))
        or actors.shape != (len(votes),)
        or scores.shape != (3, 4, 8, len(votes), 8)
        or not len(votes)
    ):
        raise ValueError("Incomplete first turn population")
    start = rounds == 0
    for speaker in np.unique(actors):
        if not (start[:, actors == speaker].sum(axis=1) == 1).all():
            raise ValueError("Expected one first turn per speaker and order")
    empty = scores[:, 2][:, start]
    if any(not np.array_equal(scores[:, i][:, start], empty) for i in (0, 1)):
        raise ValueError("First turn already has enrollment information")
    ids = np.nonzero(start)[1]
    labels = votes[ids]
    lp = recode(empty)
    guess = lp.argmax(axis=-1)
    majority = labels.max(axis=-1) > 0.5
    correct = guess[:, majority] == labels[majority].argmax(axis=-1)
    return {
        "turns_per_seed": len(ids),
        "unique_recordings": len(np.unique(ids)),
        "majority_turns": int(majority.sum()),
        "self_foreign_empty_exact": True,
        "vote_ce": float(-(lp * labels).sum(axis=-1).mean()),
        "expected_correct": float(labels[np.arange(len(ids)), guess].mean()),
        "majority": float(correct.mean()) if correct.size else None,
    }


def evaluate():
    sealed = committed(study.PRED)
    if run.capture(False) != sealed:
        raise ValueError("Full prediction replay required")
    keys, votes, pairs = panel()
    layout = designs(keys, pairs)
    summary = {}
    metrics = {}
    starts = {}
    part = run.schedule(study.data.manifest()[0])
    for arm, scores in run.frozen():
        starts[arm] = first_turn(votes, scores, part)
        for i, condition in enumerate(run.CONTROLS):
            label = f"{arm}.{condition}"
            values = measure(votes, pairs, scores[:, i])
            if set(values) != set(layout):
                raise ValueError("Incomplete results")
            metrics[label] = values
            summary[label] = {
                name: {
                    "mean": layout[name].mean(a.mean(0)),
                    "seeds": [layout[name].mean(seed) for seed in a],
                }
                for name, a in values.items()
            }
        del scores
    primary = CFG["main"] + "_vs_" + CFG["reference"]
    contrasts = {}
    for key in (primary, *CFG["secondary"]):
        a, b = key.split("_vs_")
        contrasts[key] = {
            name: effect(metrics[a][name], metrics[b][name], design)
            for name, design in layout.items()
        }
    return {
        "plan": sha(study.PLAN),
        "program": sha(HERE),
        "predictions": sha(study.PRED),
        "ballots": sha(study.data.AUDIT),
        "observations": len(keys),
        "pairs": len(pairs),
        "ratings": int(len(keys) * ratings.N),
        "actors": len(layout["majority"].actors),
        "first_turn": starts,
        "summary": summary,
        "contrasts": contrasts,
        "primary": primary,
        "passed": passed(contrasts[primary]),
        "promoted": False,
    }


def main(verify):
    result = evaluate()
    if verify:
        if result != committed(study.RESULT):
            raise ValueError("Changed listener evaluation")
    else:
        write_once(study.RESULT, result)
    print(
        "verified" if verify else "scored",
        result["observations"],
        result["pairs"],
        result["passed"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    torch.set_num_threads(1)
    main(parser.parse_args().verify)
