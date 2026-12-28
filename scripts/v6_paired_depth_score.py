import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from scripts import v6_listener_score as metrics
from scripts import v6_paired_depth_eval as inference
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once

POLICY = inference.train.SPEC["analysis"]
OUT = inference.LOCK.with_name("paired_depth_test.json")


class Pairs:
    def __init__(self, groups, actors, votes):
        if (
            len(groups) != len(votes)
            or actors.shape != (len(groups),)
            or votes.ndim != 2
            or not np.isfinite(votes).all()
            or (votes < 0).any()
        ):
            raise ValueError("Invalid rating panel")
        eligible = (votes == votes.max(axis=1, keepdims=True)).sum(axis=1) == 1
        labels = votes.argmax(axis=1)
        cells = defaultdict(list)
        owners = {}
        for i, group in enumerate(groups):
            if owners.setdefault(group, actors[i]) != actors[i]:
                raise ValueError("Cell contains more than one actor")
            if eligible[i]:
                cells[group].append(i)
        self.pairs = np.array(
            [
                (i, j)
                for indices in cells.values()
                for i, j in combinations(indices, 2)
                if labels[i] != labels[j]
            ],
            dtype=np.int64,
        )
        if not len(self.pairs):
            raise ValueError("No unique and different listener pluralities")
        self.labels = labels
        self.size = votes.shape

    def direction(self, raw):
        if raw.shape != self.size or not np.isfinite(raw).all():
            raise ValueError("Expected unnormalized scores for every valid category")
        left, right = self.pairs.T
        delta = raw[left].astype(np.float64) - raw[right]
        rows = np.arange(len(left))
        return (delta[rows, self.labels[left]] > delta[rows, self.labels[right]]).astype(float)

    def resample(self, sampler):
        return PairedDraws(sampler.codes[self.pairs[:, 0]], sampler.draws)


class PairedDraws:
    def __init__(self, codes, draws):
        self.codes = codes
        self.draws = draws

    def draw(self, values):
        if values.shape != self.codes.shape or not np.isfinite(values).all():
            raise ValueError("Invalid pair outcome coverage")
        width = self.draws.shape[1]
        count = self.draws @ np.bincount(self.codes, minlength=width)
        total = self.draws @ np.bincount(self.codes, weights=values, minlength=width)
        return float(values.mean()), np.divide(
            total, count, out=np.full_like(total, np.nan), where=count > 0
        )


def groups(panel):
    training = inference.train
    names = {
        d: [r["id"] for r in metrics.ratings.held() if r["corpus"] == d]
        for d in ("cremad", "ravdess")
    }
    by_domain = {
        key: [training.meta.utterance(name) for name in files] for key, files in names.items()
    }
    with metrics.inputs.italy.archive() as z:
        files = metrics.inputs.italy.order(z)
        names["italian"] = metrics.inputs.italian_files(z, files)
        rows = {row["file_name"]: row for row in training.growth.table.table(z, "split/test")}
    if any(metrics.inputs.italy.key(ids) != panel[k]["inputs"]["rows"] for k, ids in names.items()):
        raise ValueError("Actor and sentence metadata drift")
    by_domain["italian"] = [
        ("italian", rows[file]["actor"], rows[file]["sentence"]) for file in names["italian"]
    ]
    return by_domain


def criteria(data):
    gate = POLICY["gate"]
    primary = data["-".join(POLICY["primary"])]
    loss = primary["equal_domain"]["listener_ce"]
    full = data["deep.paired-mixed.grown"]["equal_domain"]["listener_ce"]
    direction = data["deep.paired-deep.plain"]["equal_domain"]["pair_direction"]
    return {
        "depth": loss["delta"] <= gate["depth"],
        "interval": loss["ci"][1] < gate["upper"],
        "over_reference": full["delta"] <= gate["over_reference"],
        "ranking_direction": direction["delta"] >= gate["rank_pair_min_gain"],
        "majority": all(
            primary[k]["majority_accuracy"]["delta"] >= gate["majority_floor_each_domain"]
            for k in metrics.DOMAINS
        ),
    }


def direction(root, name, pairs):
    result = {}
    for domain, comparisons in pairs.items():
        with np.load(root / "held" / name / (domain + ".npz"), allow_pickle=False) as z:
            logits = z["listener"]
        if domain == "italian":
            logits = metrics.seven(logits)
        result[domain] = {"pair_direction": comparisons.direction(logits)}
    return result


def report():
    lock = inference.verified()
    prior = metrics.predict.verified()
    panel = json.loads(metrics.inputs.LOCK.read_bytes())
    pop, german = metrics.targets(panel)
    cells = groups(panel)
    pairs = {d: Pairs(cells[d], p.actors, p.votes) for d, p in pop.items()}
    rng = np.random.default_rng(POLICY["seed"])
    actors = {d: p.actors for d, p in pop.items()} | {"emodb": german[2]}
    resampling = {d: metrics.Resample(a, rng, POLICY["bootstrap"]) for d, a in actors.items()}
    resampling_pairs = {d: p.resample(resampling[d]) for d, p in pairs.items()}
    roots = {
        name: inference.train.ROOT / lock["jobs"][name.split(".")[0]] for name in lock["models"]
    }
    for label in ("mixed.matched", "mixed.grown"):
        for seed in inference.train.SPEC["train"]["seeds"]:
            roots[f"{label}.{seed}"] = metrics.predict.train.ROOT / prior["job"]
    scores = {}
    pair_results = {}
    summaries = {}
    arms = defaultdict(list)
    for name, root in roots.items():
        arm = name.rsplit(".", 1)[0]
        arms[arm].append(name)
        raw, extra = metrics.evaluate(root, pop, german, name)
        scores[name] = raw
        pair_results[name] = direction(root, name, pairs)
        summaries[name] = {"metrics": combined(raw, pair_results[name]), "extras": extra}
    if any(len(items) != len(inference.train.SPEC["train"]["seeds"]) for items in arms.values()):
        raise ValueError("Incomplete seed grid")

    def pool(results, domains):
        return {
            arm: {d: metrics.average([results[n][d] for n in names]) for d in domains}
            for arm, names in arms.items()
        }

    single = pool(scores, actors)
    paired = pool(pair_results, pairs)
    effects = {}
    for a, b in [POLICY["primary"], *POLICY["other"]]:
        result = metrics.contrasts(single[a], single[b], resampling)
        contrasts = metrics.contrasts(paired[a], paired[b], resampling_pairs)
        for d, items in contrasts.items():
            result[d].update(items)
        effects[f"{a}-{b}"] = result
    checks = criteria(effects)
    return {
        "forecasts": digest(inference.LOCK),
        "references": digest(metrics.predict.LOCK),
        "code": {
            str(p): digest(Path(p))
            for p in (__file__, metrics.__file__, inference.train.meta.__file__)
        },
        "counts": {
            d: {
                "actors": len(set(ids)),
                "clips": len(ids),
                "pairs": len(pairs[d].pairs) if d in pairs else None,
            }
            for d, ids in actors.items()
        },
        "means": {k: combined(single[k], paired[k]) for k in arms},
        "runs": summaries,
        "effects": effects,
        "criteria": checks,
        "passed": all(checks.values()),
        "deployment": False,
    }


def combined(raw, comparisons):
    merged = metrics.summarize(raw)
    for k, values in metrics.summarize(comparisons).items():
        merged[k].update(values)
    return merged


if __name__ == "__main__":
    result = report()
    write_once(OUT, result)
    print(result["counts"], result["criteria"])
