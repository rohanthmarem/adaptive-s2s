import argparse
import csv
import io
import json
import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts import v6_italian_data as data
from scripts import v6_italian_predict as predict
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once

CLASSES = data.SPEC["classes"]
POLICY = data.SPEC["inference"]
COUNT = len(CLASSES)


@dataclass(frozen=True)
class Annotations:
    expressed: np.ndarray
    distribution: np.ndarray
    actors: np.ndarray
    partition: np.ndarray

    @property
    def plurality(self):
        return self.distribution.argmax(axis=1)

    def subset(self, index):
        return Annotations(
            self.expressed[index],
            self.distribution[index],
            self.actors[index],
            self.partition[index],
        )


def table(z, name):
    with z.open(f"emozionalmente/metadata/{name}.csv") as stream:
        return list(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig")))


def votes(files, records, expected):
    position = {name: i for i, name in enumerate(files)}
    if len(position) != len(files) or expected < 1:
        raise ValueError("Invalid recording manifest")
    amounts = np.zeros((len(files), COUNT), np.int32)
    quality = Counter()
    pairs = set()
    for r in records:
        name = r["file_name"]
        if name not in position or r["audio_quality"] not in ("good", "bad"):
            raise ValueError("Unknown evaluation")
        amounts[position[name], CLASSES.index(r["emotion_recognized"])] += 1
        pairs.add((name, r["evaluator"]))
        quality[r["audio_quality"]] += 1
    if not np.all(amounts.sum(1) == expected):
        raise ValueError("Incomplete listener coverage")
    return amounts / expected, {
        "judgements": len(records),
        "quality": dict(quality),
        "raters": len({r["evaluator"] for r in records}),
        "repeat_evaluator_rows": len(records) - len(pairs),
    }


def annotations(z, files):
    spec = data.SPEC["partition"]
    samples = {r["file_name"]: r for r in table(z, "samples")}
    if set(samples) != set(files) or len(samples) != spec["recordings"]:
        raise ValueError("Unexpected sample metadata")
    partition = {}
    groups = {}
    for name in ("train", "dev", "test"):
        block = table(z, "split/" + name)
        if [len(block), len({r["actor"] for r in block})] != spec[name]:
            raise ValueError("Mismatched split")
        for r in block:
            clip = r["file_name"]
            if clip not in samples or clip in partition:
                raise ValueError("Invalid fold assignment")
            record = samples[clip]
            for field in ("actor", "sentence", "emotion_expressed"):
                if r[field] != record[field]:
                    raise ValueError("Split annotation mismatch")
            if (
                r["sentence_language"].lower() != record["sentence_language"].lower()
                or record["sentence_language"].lower() != "italian"
            ):
                raise ValueError("Unknown language")
            if groups.setdefault(r["actor"], name) != name:
                raise ValueError("Repeated speaker between splits")
            partition[clip] = name
    if (
        len(groups) != spec["actors"]
        or len({r["sentence"] for r in samples.values()}) != spec["templates"]
    ):
        raise ValueError("Speaker or sentence inventory changed")
    records = table(z, "evaluations")
    distribution, checks = votes(files, records, spec["judgements_per_clip"])
    if checks["raters"] != spec["raters"]:
        raise ValueError("Unexpected number of evaluators")
    checks["shared_actor_rater_ids"] = len(
        set(groups) & {r["evaluator"] for r in records}
    )
    checks["self_rating_rows"] = sum(
        samples[r["file_name"]]["actor"] == r["evaluator"] for r in records
    )
    raw = Annotations(
        np.array([CLASSES.index(samples[clip]["emotion_expressed"]) for clip in files]),
        distribution,
        np.array([samples[clip]["actor"] for clip in files]),
        np.array([partition[clip] for clip in files]),
    )
    return raw, checks


def per_clip(ann, actor, listener):
    n = len(ann.actors)
    y, p = ann.expressed, ann.distribution
    if (
        any(
            x.shape != (n, COUNT) or not np.isfinite(x).all()
            for x in (actor, listener, p)
        )
        or not np.allclose(p.sum(1), 1)
        or p.min() < 0
    ):
        raise ValueError("Missing or invalid posterior")
    logq = listener.astype(float) - np.max(listener, axis=1, keepdims=True)
    logq -= np.log(np.exp(logq).sum(axis=1, keepdims=True))
    q = np.exp(logq)
    choice = listener.argmax(1)
    agreement = (q * p).sum(axis=1)
    return {
        "cross_entropy": -(p * logq).sum(axis=1),
        "accuracy_expressed": (actor.argmax(1) == y).astype(float),
        "accuracy_plurality": (choice == ann.plurality).astype(float),
        "expected_agreement": agreement,
        "top1_rater_agreement": p[np.arange(n), choice],
        "brier": ((p - q) ** 2).sum(axis=1),
        "mean_rater_brier": (q**2).sum(axis=1) - 2 * agreement + 1,
    }


def confusion(target, pred):
    counts = np.bincount(COUNT * target + pred, minlength=COUNT * COUNT).reshape(
        COUNT, COUNT
    )
    n = counts.sum(axis=1)
    if not n.min():
        raise ValueError("Absent evaluation class")
    return float((counts.diagonal() / n).mean()), counts.tolist()


def metrics(ann, actor, listener):
    pieces = per_clip(ann, actor, listener)
    p = ann.distribution
    best = p.max(axis=1)
    tie = (p == best[:, None]).sum(axis=1) > 1
    estimate = listener.argmax(axis=1)
    expressed = confusion(ann.expressed, actor.argmax(axis=1))
    plurality = confusion(ann.plurality, estimate)

    def subset(mask):
        return {
            "n": int(mask.sum()),
            **{
                k: float(x[mask].mean()) if mask.any() else None
                for k, x in pieces.items()
            },
        }

    support = p[np.arange(len(p)), estimate]
    return subset(np.ones(len(p), bool)) | {
        "uar_expressed": expressed[0],
        "expressed_confusion": expressed[1],
        "uar_plurality": plurality[0],
        "plurality_confusion": plurality[1],
        "plurality_ties": int(tie.sum()),
        "tied_plurality_coverage": float((support[tie] == best[tie]).mean())
        if tie.any()
        else None,
        "consensus": subset(best == 1),
        "disagreement": subset(ann.expressed != ann.plurality),
        "untied": subset(~tie),
    }


def paired(changes, actors, draws=POLICY["resamples"]):
    if (
        changes.ndim != 2
        or changes.shape[1] != len(actors)
        or not np.isfinite(changes).all()
        or draws < 1
    ):
        raise ValueError("Expected paired seed by clip differences")
    delta = changes.mean(axis=0)
    _, clusters, counts = np.unique(actors, return_inverse=True, return_counts=True)
    m = len(counts)
    if m < 2:
        raise ValueError("Need more than one test actor")
    sums = np.bincount(clusters, weights=delta)
    rng = np.random.default_rng(POLICY["seed"])
    samples = []
    for a in range(0, draws, 250):
        pick = rng.integers(m, size=(min(250, draws - a), m))
        samples.append(sums[pick].sum(1) / counts[pick].sum(1))
    return {
        "delta": float(delta.mean()),
        "interval95": np.quantile(np.concatenate(samples), [0.025, 0.975]).tolist(),
        "wins": int((sums > 0).sum()),
        "losses": int((sums < 0).sum()),
        "clusters": m,
        "balanced_actor_delta": float((sums / counts).mean()),
        "seed_delta": changes.mean(axis=1).tolist(),
    }


def read_committed(path):
    content = path.read_bytes()
    if subprocess.check_output(["git", "show", f"HEAD:{path.as_posix()}"]) != content:
        raise ValueError("Commit predictions before reading evaluations")
    return json.loads(content)


def verified(stage, files):
    path = data.EXP / f"italian_{stage}_predictions.json"
    mark = read_committed(path)
    if predict.receipt(stage, files) != mark:
        raise ValueError("Frozen predictions no longer match")
    outputs = {}
    for arm, params in mark["arms"].items():
        arrays = {"actor": [], "listener": []}
        for out, *_ in predict.batches(arm, files, params["weights"]):
            with np.load(out) as saved:
                for tag, blocks in arrays.items():
                    blocks.append(saved[tag])
        outputs[arm] = tuple(np.concatenate(blocks) for blocks in arrays.values())
    return digest(path), outputs


def groups(arms):
    repeats = {}
    for arm in arms:
        prefix, sep, seed = arm.rpartition(".")
        if not sep:
            repeats[arm] = [arm]
        elif seed.isdigit():
            repeats.setdefault(prefix, []).append(arm)
        else:
            raise ValueError("Invalid seed")
    for k, names in repeats.items():
        if len(names) > 1:
            repeats[k] = sorted(names)
    return repeats


def contrasts(stage):
    if stage != "adaptation":
        return data.SPEC["zero_shot"]["contrasts"][stage]
    return [
        (f"{arm}.all", base)
        for arm in predict.STAGES[stage]
        for base in (arm, f"{arm}.readout")
    ] + [("wide.all", "continued.all")]


def pair(left, right, actors):
    if len(left) != len(right) and min(len(left), len(right)) != 1:
        raise ValueError("Unpaired seeds")
    result = {}
    for metric in left[0]:
        a, b = (np.stack([x[metric] for x in series]) for series in (left, right))
        outcome = paired(a - b, actors)
        outcome["positive_favors"] = (
            "right"
            if metric in ("cross_entropy", "brier", "mean_rater_brier")
            else "left"
        )
        result[metric] = outcome
    return result


def evaluate(ann, matrix, session):
    metric = {}
    pieces = {}
    for arm, (x, y) in matrix.items():
        metric[arm] = metrics(ann, x, y)
        pieces[arm] = per_clip(ann, x, y)
    sets = groups(pieces)
    results = {}
    for lhs, rhs in contrasts(session):
        left, right = ([pieces[k] for k in sets[group]] for group in (lhs, rhs))
        results[lhs + "/" + rhs] = pair(left, right, ann.actors)
    p = ann.distribution
    n = len(p)
    return {
        "n": n,
        "actors": len(set(ann.actors.tolist())),
        "listener_entropy": float(-(p * np.log(np.maximum(p, 1e-20))).sum(1).mean()),
        "uniform_cross_entropy": float(np.log(COUNT)),
        "uniform_brier": float(((p - 1 / COUNT) ** 2).sum(1).mean()),
        "vote_mass": p.mean(0).tolist(),
        "plurality_counts": np.bincount(ann.plurality, minlength=COUNT).tolist(),
        "expressed_counts": np.bincount(ann.expressed, minlength=COUNT).tolist(),
        "intention_plurality_agreement": float((ann.expressed == ann.plurality).mean()),
        "arms": metric,
        "seed_averages": {
            group: {
                k: float(np.mean([metric[arm][k] for arm in names]))
                for k in (
                    "cross_entropy",
                    "brier",
                    "accuracy_plurality",
                    "accuracy_expressed",
                    "uar_expressed",
                    "uar_plurality",
                    "expected_agreement",
                )
            }
            for group, names in sets.items()
        },
        "comparisons": results,
    }


def run(stage):
    sources = list(predict.STAGES)[: list(predict.STAGES).index(stage) + 1]
    inputs = {}
    receipts = {}
    with data.archive() as z:
        files = data.order(z)
        for source in sources:
            receipts[source], arms = verified(source, files)
            inputs.update(arms)
        ann, audit = annotations(z, files)
    info = {
        "stage": stage,
        "protocol": digest(data.PLAN),
        "receipt": receipts,
        "program": digest(Path(__file__)),
        "ratings": audit,
        "classes": CLASSES,
        "population": {},
    }
    for name, sel in (
        ("archive", np.ones(len(files), bool)),
        ("test", ann.partition == "test"),
    ):
        section = evaluate(
            ann.subset(sel),
            {k: (x[sel], y[sel]) for k, (x, y) in inputs.items()},
            stage,
        )
        info["population"][name] = section
        print(
            name,
            section["n"],
            {
                k: round(v["cross_entropy"], 4)
                for k, v in section["seed_averages"].items()
            },
            flush=True,
        )
    destination = data.EXP / f"italian_{stage}.json"
    write_once(destination, info)
    print(destination, digest(destination))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=list(predict.STAGES))
    run(parser.parse_args().stage)
