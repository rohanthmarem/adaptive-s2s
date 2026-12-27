import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.special import log_softmax

from scripts import v6_rav_ratings_data as data
from scripts import v6_rav_ratings_fit as fit
from scripts import v6_rav_ratings_predict as predict
from scripts import v6_transfer_score as release
from scripts.v6_cache import digest

SPEC = data.SPEC["evaluation"]
ESTIMANDS = data.EXPERIMENT / "rav_ratings_estimands.json"


class Votes:
    def __init__(self, rows):
        if not rows or len({len(row) for row in rows}) != 1 or not rows[0]:
            raise ValueError("Inconsistent vote counts")
        self.count = len(rows[0])
        counts = np.zeros((len(rows), 8), int)
        for i, answers in enumerate(rows):
            for value in answers:
                if value is not None:
                    if not 0 <= value < 8:
                        raise ValueError("Unknown label")
                    counts[i, value] += 1
        self.named = counts.sum(axis=1)
        self.mass = counts / np.maximum(self.named, 1)[:, None]
        self.raw = counts / self.count
        self.majority = counts.max(axis=1) > self.count / 2
        self.choice = counts.argmax(axis=1)

    def summary(self, y):
        return {
            "clips": len(y),
            "votes": len(y) * self.count,
            "none": int((self.count - self.named).sum()),
            "unassigned": int((self.named == 0).sum()),
            "strict_majority": int(self.majority.sum()),
            "disagreed": int((self.majority & (self.choice != y)).sum()),
            "intended_agreement": float(self.raw[np.arange(len(y)), y].mean()),
            "max_raw_agreement": float(self.raw.max(1).mean()),
        }


def components(logits, votes, y):
    logp = log_softmax(logits.astype(float), axis=1)
    p = np.exp(logp)
    pred = logp.argmax(1)
    q = votes.mass
    valid = votes.named > 0
    if p.shape != q.shape or y.shape != pred.shape or not np.isfinite(logp).all():
        raise ValueError("Different forecast population")
    idx = np.arange(len(y))
    same = pred == y
    matched = pred == votes.choice
    relaxed = np.isin(pred, [4, 6]) & np.isin(y, [4, 6])
    return {
        "ce": np.where(valid, -(logp * q).sum(1), np.nan),
        "brier": np.where(valid, np.square(p - q).sum(1), np.nan),
        "expected_brier": np.where(
            valid, 1 + np.square(p).sum(1) - 2 * (p * q).sum(1), np.nan
        ),
        "raw": votes.raw[idx, pred],
        "named": np.where(valid, q[idx, pred], np.nan),
        "majority": np.where(votes.majority, matched, np.nan),
        "against_prompt": np.where(
            votes.majority & (votes.choice != y), matched, np.nan
        ),
        "actor": same.astype(float),
        "actor_relaxed": (same | relaxed).astype(float),
    }


def paired(delta, groups, draws=SPEC["draws"]):
    good = np.isfinite(delta)
    speakers, index = np.unique(groups, return_inverse=True)
    totals = np.bincount(index[good], delta[good], minlength=len(speakers))
    counts = np.bincount(index[good], minlength=len(speakers))
    if counts.sum() == 0:
        return None
    rng = np.random.default_rng(SPEC["seed"])
    sample = rng.integers(0, len(speakers), size=(draws, len(speakers)))
    denominator = counts[sample].sum(1)
    draws_values = totals[sample].sum(1)[denominator > 0] / denominator[denominator > 0]
    result = {
        "mean": float(totals.sum() / counts.sum()),
        "n": int(counts.sum()),
        "groups": len(counts),
        "positive": int((totals > 0).sum()),
        "negative": int((totals < 0).sum()),
        "ci95": np.quantile(draws_values, [0.025, 0.975]).tolist(),
        "draws": len(draws_values),
    }
    if len(speakers) <= 5:
        signs = np.array(list(itertools.product((-1, 1), repeat=len(speakers))))
        result.update(
            sign_patterns=len(signs),
            p=float(np.mean(np.abs(signs @ totals) >= abs(totals.sum()) - 1e-12)),
            by_speaker=[
                float(x / n) if n else None for x, n in zip(totals, counts, strict=True)
            ],
        )
    return result


def baselines(y, labels, training):
    if (
        set(labels) != set(range(8))
        or training.shape != (len(labels), 8)
        or not np.allclose(training.sum(1), 1)
    ):
        raise ValueError("Bad control labels")
    means = np.stack([training[labels == j].mean(0) for j in range(8)])
    return {
        "uniform": np.full((len(y), 8), 1 / 8),
        "train_prior": np.tile(training.mean(0), (len(y), 1)),
        "intended_smoothing_oracle": 0.92 * np.eye(8)[y] + 0.01,
        "train_confusion_given_intended_oracle": means[y],
    }


def summarize(metrics):
    return {
        k: float(np.nanmean(v)) if np.isfinite(v).any() else None
        for k, v in metrics.items()
    }


def evaluate(actor, live, y, votes):
    metrics = components(live, votes["validity"], y)
    act = components(actor, votes["validity"], y)
    metrics["unmixed_actor"] = act["actor"]
    metrics["unmixed_actor_relaxed"] = act["actor_relaxed"]
    for tag in ("Time1", "Time2"):
        check = components(live, votes[tag], y)
        for k in ("raw", "ce", "expected_brier"):
            metrics[f"{tag}_{k}"] = check[k]
    pred = live.argmax(1)
    main = votes["validity"]

    def recall(mask, reference):
        return [
            [
                int(((reference == i) & mask & (pred == i)).sum()),
                int(((reference == i) & mask).sum()),
            ]
            for i in range(8)
        ]

    return metrics, summarize(metrics) | {
        "actor_recall": recall(np.ones(len(y), bool), y),
        "majority_recall": recall(main.majority, main.choice),
        "predicted": np.bincount(pred, minlength=8).tolist(),
    }


def judgments(rows):
    lock = data.verified()
    items = {k: r for k, r in data.records().items() if r["split"] == "test"}
    names = {r["id"]: key for key, r in items.items()}
    if (
        len(rows) != 300
        or {r["id"] for r in rows} != set(names)
        or len({r["speaker"] for r in rows}) != 5
    ):
        raise ValueError("Unexpected listener test rows")
    answers = data.responses(items)
    by_id = {}
    mismatches = {}
    for tag, raw in answers.items():
        scheme = lock["scheme"][tag]
        mismatches[tag] = data.errors(
            scheme, [(r["label"], *raw[k]) for k, r in items.items()]
        )
        by_id[tag] = data.transcript(items, raw, scheme)
    first = [by_id["validity"][r["id"]] for r in rows]
    repeat = [by_id["retest"][r["id"]] for r in rows]
    if any(len(v) != 10 for v in first) or any(len(v) != 2 for v in repeat):
        raise ValueError("Missing listener responses")
    return {
        "validity": Votes(first),
        "Time1": Votes([[v[0]] for v in repeat]),
        "Time2": Votes([[v[1]] for v in repeat]),
    }, mismatches


def held():
    rows = [
        dict(r, split="test")
        for r in json.loads(data.META.read_bytes())
        if r["fold"] == -1
    ]
    release.validate(rows)
    return rows


def comparisons(models):
    for name in models:
        for a, b in [
            ("fixed", "legacy"),
            ("calibration", "legacy"),
            ("fixed", "calibration"),
            ("search", "legacy"),
            ("search", "fixed"),
        ]:
            yield f"{name}.{a}", f"{name}.{b}"
        yield f"{name}.fixed", release.CONTROL
    for key in data.SPEC["arms"]:
        yield f"{models[1]}.{key}", f"{models[0]}.{key}"


def run(stage):
    data.committed(ESTIMANDS)
    rows = held()
    corpus, intended, votes = release.validate(rows)
    predictions = predict.read(stage, rows)
    rav = corpus == "ravdess"
    speakers = np.array([r["speaker"] for r in rows])
    y = intended[rav]
    ratings, mismatches = judgments([r for r in rows if r["corpus"] == "ravdess"])
    dev = json.loads(data.DEVELOPMENT.read_bytes())
    train = [r for r in data.records().values() if r["split"] == "train"]
    labels = np.array([r["label"] for r in train])
    training = np.array([dev[r["id"]] or [1 / 8] * 8 for r in train])
    reference = baselines(y, labels, training)
    report = {
        "code": digest(Path(__file__)),
        "lock": digest(fit.path(stage, "predictions")),
        "estimands": digest(ESTIMANDS),
        "mismatched_source_accuracy": mismatches,
        "ratings": {k: v.summary(y) for k, v in ratings.items()},
        "arms": {},
        "controls": {},
        "paired": {},
    }
    for name, prob in reference.items():
        logits = np.log(np.maximum(prob, 1e-12))
        _, scores = evaluate(logits, logits, y, ratings)
        report["controls"][name] = scores | {"clipped": int((prob < 1e-12).sum())}
    results, guards = {}, {}
    for name, (actor, live) in predictions.items():
        metrics, scores = evaluate(actor[rav], live[rav], y, ratings)
        control = release.values(live, corpus, intended, votes)
        groups = {
            k: np.where(control[k][1], control[k][0], np.nan)[~rav]
            for k in ("listener_ce", "listener", "unrestricted")
        }
        results[name] = metrics
        guards[name] = groups
        report["arms"][name] = scores | {"cremad": summarize(groups)}
    for a, b in comparisons(data.SPEC["stages"][stage]):
        diff = {
            k: paired(x - results[b][k], speakers[rav]) for k, x in results[a].items()
        }
        diff["cremad"] = {
            k: paired(x - guards[b][k], speakers[~rav]) for k, x in guards[a].items()
        }
        report["paired"][f"{a}-{b}"] = diff
    target = fit.path(stage, "test")
    data.write_once(target, report)
    primary = next(iter(report["paired"].values()))
    print(stage, report["ratings"], primary["ce"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=data.SPEC["stages"])
    run(cli.parse_args().stage)
