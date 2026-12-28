import argparse
import csv
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from scripts import v6_mcae as data
from scripts import v6_mcae_predict as inference
from scripts import v6_subesco_score as base
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

SPEC = data.SPEC
PUB = data.PUB
LABELS = PUB["order"]
N = PUB["votes"]


def inclusion(counts, target):
    x = np.asarray(counts)
    if (
        x.shape != (len(LABELS),)
        or x.dtype.kind not in "iu"
        or x.min() < 0
        or x.sum() != N
        or not 0 <= target < len(x)
    ):
        raise ValueError("Expected a seven-way ballot of 40 valid votes")
    own = int(x[target]) * 100
    rival = int(np.delete(x, target).max()) * 100
    return (own >= 43 * N and rival < 43 * N, own > 45 * N and rival < 45 * N)


def accumulate(rows, actor):
    by_item = defaultdict(set)
    listeners = set()
    totals = defaultdict(lambda: [0] * len(LABELS))
    for row in rows:
        name = row["filename"].strip()
        rater = row["username"].strip()
        category = row["emotionresult"].strip()
        intensity = float(row["intensity"])
        if (
            data.parse(name).actor != actor
            or not rater
            or rater in by_item[name]
            or category not in LABELS
            or not intensity.is_integer()
            or not 1 <= intensity <= 9
        ):
            raise ValueError("Invalid, duplicate or unexpected listener ballot")
        by_item[name].add(rater)
        listeners.add(rater)
        totals[name][LABELS.index(category)] += 1
    if not totals or any(len(x) != N for x in by_item.values()):
        raise ValueError("Incomplete or oversized vote group")
    return dict(totals), listeners


def pair_design(keys, votes):
    if (
        votes.shape != (len(keys), len(LABELS))
        or not np.isfinite(votes).all()
        or (votes < 0).any()
        or not np.allclose(votes.sum(1), 1, atol=1e-10, rtol=0)
        or len(set(keys)) != len(keys)
    ):
        raise ValueError("Incompatible vote population")
    groups = defaultdict(list)
    choices = votes.argmax(1)
    for i, key in enumerate(keys):
        if votes[i, choices[i]] > 0.5:
            groups[key.actor, key.sentence].append(i)
    pairs = [
        (i, j, choices[i], choices[j])
        for group in groups.values()
        for i, j in combinations(group, 2)
        if choices[i] != choices[j]
    ]
    if not pairs:
        raise ValueError("No eligible same-speaker contrasts")
    return np.array(pairs, dtype=np.int64)


def census():
    totals = {}
    listeners = set()
    by_actor = []
    for actor, (name, stamp) in enumerate(data.files(True).items(), 1):
        path = data.check_file(data.ROOT / name, stamp)
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            rows = csv.DictReader(f)
            if rows.fieldnames is None or not {
                "filename",
                "emotionresult",
                "username",
                "intensity",
            }.issubset(rows.fieldnames):
                raise ValueError("Unexpected MCAE ballot columns")
            counts, people = accumulate(rows, actor)
        if totals.keys() & counts.keys() or listeners & people:
            raise ValueError("Unexpected cross-actor listener or recording overlap")
        totals.update(counts)
        listeners.update(people)
        by_actor.append(len(counts))
    if (
        len(totals) != PUB["assessed"]
        or len(listeners) != PUB["raters"]
        or by_actor != PUB["actors"]
    ):
        raise ValueError("Listener or actor denominator differs from the publication")
    return totals, {
        "ballots": len(totals) * N,
        "recordings": len(totals),
        "raters": len(listeners),
        "assessed_by_actor": by_actor,
    }


def agreement(released, selected):
    return {
        "count": len(selected),
        "both": len(released & selected),
        "in_archive_only": len(released - selected),
        "in_filter_only": len(selected - released),
    }


def selection(names, ballots):
    released = set(names)
    if len(released) != len(names) or not released.issubset(ballots):
        raise ValueError("Missing or duplicate Mandarin ballot keys")
    paper = set()
    script = set()
    for name, counts in ballots.items():
        a, b = inclusion(counts, data.parse(name).emotion)
        if a:
            paper.add(name)
        if b:
            script.add(name)
    return {
        "paper": agreement(released, paper),
        "code": agreement(released, script),
        "intersection": len(paper & script),
    }


def population():
    lock = inference.verified()
    names, _ = data.manifest()
    counts, report = census()
    report.update(selection(names, counts))
    keys = [data.parse(n) for n in names]
    p = np.array([counts[name] for name in names], dtype=float) / N
    targets = np.array([k.emotion for k in keys])
    pairs = pair_design(keys, p)
    grid = data.grid(names)
    cell = Counter((k.actor, k.sentence) for k in keys)
    confusion = np.eye(len(LABELS))[targets].T @ np.rint(p * N)
    if lock["size"] != len(names) or int(confusion.sum()) != N * len(names):
        raise ValueError("Row or vote denominator mismatch")
    report.update(
        inputs=digest(data.INPUTS),
        predictions=digest(data.LOCK),
        scoring={
            str(Path(p).name): digest(Path(p))
            for p in (__file__, base.__file__, base.reference.__file__, base.affect.__file__)
        },
        class_order=LABELS,
        grid=grid,
        matches_body=grid["class"] == PUB["body"],
        matches_table=grid["class"] == PUB["table4"],
        matches_table_speakers=grid["actor"] == PUB["valid_by_actor"],
        released_ballots=N * len(names),
        strict_majority=int((p.max(1) > 0.5).sum()),
        actor_plurality_rate=float((p[np.arange(len(names)), targets] == p.max(1)).mean()),
        observed_listener_match=float(p[np.arange(len(names)), targets].mean()),
        ballot_entropy=float(-(p * np.log(np.where(p > 0, p, 1))).sum(1).mean()),
        votes_by_intent=confusion.astype(int).tolist(),
        eligible_pairs=len(pairs),
        possible_pairs=sum(n * (n - 1) // 2 for n in cell.values()),
    )
    return keys, p, pairs, report


def sign_test(actor_delta):
    x = np.asarray(actor_delta)
    if x.ndim != 1 or not np.isfinite(x).all() or not len(x):
        raise ValueError("Non-finite or empty actor differences")
    wins = int((x < 0).sum())
    losses = int((x > 0).sum())
    n = wins + losses
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)


class Design:
    def __init__(self, actors, lines, draws, seed):
        if actors.shape != lines.shape or actors.ndim != 1 or not len(actors):
            raise ValueError("Incomplete actor and script identifiers")
        self.actors, self.actor = np.unique(actors, return_inverse=True)
        self.lines, self.line = np.unique(lines, return_inverse=True)
        self.n = len(self.actors)
        self.m = len(self.lines)
        if min(self.n, self.m) < 2 or draws < 1:
            raise ValueError("Too few actors, scripts or resamples")
        rng = np.random.default_rng(seed)
        self.people = rng.multinomial(self.n, np.full(self.n, 1 / self.n), size=draws)
        self.scripts = rng.multinomial(self.m, np.full(self.m, 1 / self.m), size=draws)
        self.index = self.actor * self.m + self.line

    def cells(self, values):
        if values.shape != self.actor.shape or np.isinf(values).any():
            raise ValueError("Invalid item values")
        valid = np.isfinite(values)
        sums = np.bincount(
            self.index, weights=np.where(valid, values, 0.0), minlength=self.n * self.m
        )
        counts = np.bincount(self.index, weights=valid, minlength=self.n * self.m)
        total = sums.reshape(self.n, self.m)
        count = counts.reshape(self.n, self.m)
        if (count.sum(1) == 0).any():
            raise ValueError("An actor has no eligible items")
        return total, count, total.sum(1) / count.sum(1)

    def mean(self, values):
        return float(self.cells(values)[2].mean())

    def effect(self, values):
        total, count, actor = self.cells(values)
        single = self.people @ actor / self.n
        denom = self.scripts @ count.T
        resampled = np.divide(
            self.scripts @ total.T, denom, where=denom > 0, out=np.zeros_like(denom)
        )
        good = np.all((denom > 0) | (self.people == 0), axis=1)
        crossed = np.sum(self.people[good] * resampled[good], axis=1) / self.n
        if len(crossed) < 0.95 * len(single):
            raise ValueError("Too few supported crossed resamples")
        loo = (actor.sum() - actor) / (self.n - 1)
        return {
            "n": int(count.sum()),
            "delta": float(actor.mean()),
            "by_actor": actor.tolist(),
            "pooled": float(np.nanmean(values)),
            "ci": np.quantile(single, [0.025, 0.975]).tolist(),
            "crossed_ci": np.quantile(crossed, [0.025, 0.975]).tolist(),
            "draws": len(single),
            "valid": len(crossed),
            "lower": int((actor < 0).sum()),
            "higher": int((actor > 0).sum()),
            "sign_p": sign_test(actor),
            "leave_one_out": [float(loo.min()), float(loo.max())],
        }


def gate(effects):
    ce = effects["listener_ce"]
    limits = SPEC["gate"]
    return {
        "ce": ce["delta"] <= -limits["min_gain_nats"],
        "actor": ce["ci"][1] < limits["upper_ci"],
        "crossed": ce["crossed_ci"][1] < limits["crossed_upper"],
        "sign": ce["sign_p"] <= limits["exact_sign_max"],
        "majority": effects["majority_accuracy"]["delta"] >= limits["majority_floor"],
    }


def metrics(keys, p, pairs, raw):
    out = base.measure(keys, p, pairs, raw)
    i, j, y, z = pairs.T
    scores = raw["listener"]
    guess = scores.argmax(1)
    out["listener_pair_reversed"] = ((guess[i] == z) & (guess[j] == y)).astype(float)
    out["listener_pair_backward"] = (
        (scores[i, z] - scores[i, y]) + (scores[j, y] - scores[j, z]) > 0
    ).astype(float)
    intended = np.array([k.emotion for k in keys])
    index = np.array([k.actor for k in keys]) * len(LABELS) + intended
    counts = np.bincount(index)[index]
    n_classes = len(LABELS)
    if len(np.unique(index)) != n_classes * len(PUB["actors"]):
        raise ValueError("An actor lacks an intended emotion")
    total = np.bincount(index // n_classes)[index // n_classes]
    out["actor_macro_recall"] = out["actor_accuracy"] * total / (n_classes * counts)
    return out


def estimate():
    audit = committed(data.AUDIT)
    keys, p, pairs, report = population()
    if report != audit:
        raise ValueError("Different Mandarin evaluation population")
    boot = SPEC["bootstrap"]
    actor = np.array([k.actor for k in keys])
    sentence = np.array([k.sentence for k in keys])
    single = Design(actor, sentence, boot["draws"], boot["seed"])
    idx = pairs[:, 0]
    paired = Design(actor[idx], sentence[idx], boot["draws"], boot["seed"])

    def design(metric):
        return paired if metric.startswith("listener_pair_") else single

    def summarize(features):
        return {name: design(name).mean(x) for name, x in features.items()}

    groups = defaultdict(list)
    runs = {}
    for model, sha in committed(data.LOCK)["models"].items():
        path = inference.BANK / (model + ".npz")
        if digest(path) != sha:
            raise ValueError("Changed frozen prediction scores")
        with np.load(path, allow_pickle=False) as file:
            x = metrics(keys, p, pairs, file)
        groups[model.rsplit(".", 1)[0]].append(x)
        runs[model] = summarize(x)
    means = {name: base.reference.average(v) for name, v in groups.items()}
    if set(means) != set(SPEC["models"]):
        raise ValueError("Incomplete model groups")
    primary, reference = SPEC["main"]
    effects = {}
    for other in SPEC["comparisons"]:
        effects[other] = {}
        for metric, v in means[primary].items():
            w = means[other][metric]
            if not np.array_equal(np.isnan(v), np.isnan(w)):
                raise ValueError("Comparison population changed")
            effects[other][metric] = design(metric).effect(v - w)
    screen = gate(effects[reference])
    return {
        "labels": digest(data.AUDIT),
        "design": digest(data.PLAN),
        "primary": SPEC["main"],
        "actors": single.actors.tolist(),
        "seeds": SPEC["seeds"],
        "runs": runs,
        "equal_actor": {name: summarize(v) for name, v in means.items()},
        "pooled": {name: base.summary(v) for name, v in means.items()},
        "effects": effects,
        "gate": screen,
        "passed": all(screen.values()),
        "promotion": False,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["audit", "score"])
    if cli.parse_args().stage == "audit":
        *_, record = population()
        write_once(data.AUDIT, record)
        print(record["grid"], record["paper"], record["code"], record["eligible_pairs"])
    else:
        result = estimate()
        write_once(data.RESULT, result)
        print(result["gate"], result["effects"][SPEC["main"][1]]["listener_ce"])
