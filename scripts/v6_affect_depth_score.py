from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import log_softmax

from scripts import v6_affect_depth as trial
from scripts import v6_italian_predict as transfer
from scripts import v6_italian_score as italy
from scripts import v6_rav_ratings_score as rav
from scripts.v6_cache import digest

SPEC = trial.SPEC
BOOT = SPEC["bootstrap"]


def measure(actor, live, votes, expressed, majority):
    valid = votes.sum(1) > 0
    if (
        votes.ndim != 2
        or actor.shape != live.shape
        or actor.shape != votes.shape
        or not np.isfinite((actor, live, votes)).all()
        or votes.min() < 0
        or expressed.shape != valid.shape
        or majority.shape != valid.shape
        or not np.allclose(votes[valid].sum(1), 1, atol=5e-4)
        or (majority & ~valid).any()
        or majority.dtype.kind != "b"
        or expressed.dtype.kind not in "iu"
        or np.any((expressed < 0) | (expressed >= actor.shape[1]))
    ):
        raise ValueError("Invalid actor or listener population")
    q = votes / np.where(valid, votes.sum(1), 1)[:, None]
    logp = log_softmax(live.astype(float), axis=1)
    p = np.exp(logp)
    pred = live.argmax(1)
    return {
        "listener_ce": np.where(valid, -(q * logp).sum(1), np.nan),
        "expected_agreement": np.where(valid, (p * q).sum(1), np.nan),
        "majority_accuracy": np.where(majority, pred == q.argmax(1), np.nan),
        "actor_accuracy": (actor.argmax(1) == expressed).astype(float),
        "brier": np.where(valid, np.square(p - q).sum(1), np.nan),
        "top1_agreement": np.where(valid, q[np.arange(len(q)), pred], np.nan),
    }


class Resampling:
    def __init__(self, actors, rng):
        labels, self.group = np.unique(actors, return_inverse=True)
        n = len(labels)
        self.draws = rng.multinomial(n, np.full(n, 1 / n), size=BOOT["draws"]).astype(float)

    def draw(self, values):
        if values.shape != self.group.shape or np.isinf(values).any():
            raise ValueError("Different population")
        valid = np.isfinite(values)
        counts = np.bincount(self.group, weights=valid)
        totals = self.draws @ counts
        if totals.min() < 1:
            raise ValueError("An actor resample has no eligible outcomes")
        sums = np.bincount(self.group, weights=np.where(valid, values, 0))
        draws = (self.draws @ sums) / totals
        return float(sums.sum() / counts.sum()), draws


@dataclass(frozen=True)
class Population:
    actors: np.ndarray
    y: np.ndarray
    votes: np.ndarray
    majority: np.ndarray
    select: np.ndarray


def populations():
    rows = rav.held()
    corpus, y, votes = trial.release.validate(rows)
    speakers = np.array([r["speaker"] for r in rows])
    cre = corpus == "cremad"
    ratings, _ = rav.judgments([r for r in rows if r["corpus"] == "ravdess"])
    valid = ratings["validity"]
    with trial.italian.archive() as z:
        files = trial.italian.order(z)
        annotations, _ = italy.annotations(z, files)
    mask = annotations.partition == "test"
    target = annotations.subset(mask)
    result = {
        "cremad": Population(speakers[cre], y[cre], votes[cre], votes[cre].max(1) > 0.5, cre),
        "ravdess": Population(speakers[~cre], y[~cre], valid.mass, valid.majority, ~cre),
        "italian": Population(
            target.actors,
            target.expressed,
            target.distribution,
            target.distribution.max(1) > 0.5,
            mask,
        ),
    }
    expected = list(zip(SPEC["source"]["test"], SPEC["source"]["actor_count"], strict=True)) + [
        (SPEC["transfer"]["clips"], SPEC["transfer"]["speakers"])
    ]
    if [(len(sample.y), len(np.unique(sample.actors))) for sample in result.values()] != expected:
        raise ValueError("Held-out voices differ")
    return result, files


def contrasts(plan):
    keys = [tuple(pair) for pair in SPEC["secondary"]]
    for name in plan:
        for kind in ("exit", "select"):
            keys.append((name + "." + kind, name + ".last"))
    return keys


def read_arrays(files, arm):
    base = trial.ROOT / arm
    with np.load(base / "source.npz", allow_pickle=False) as z:
        source = dict(z)
    pieces = []
    for path, _, _ in trial.italian.source(files):
        with np.load(base / "italian" / path.name, allow_pickle=False) as z:
            pieces.append(dict(z))
    external = {k: transfer.seven(np.concatenate([p[k] for p in pieces])) for k in source}
    return source, external


def metrics(plan, cohorts, files):
    out = {}
    for arm, state in plan.items():
        source, external = read_arrays(files, arm)
        spec = state["selection"]
        for mode, index in spec["selected"].items():
            view = spec["grid"][index]["view"]
            current = out[arm + "." + mode] = {}
            for key, pop in cohorts.items():
                table = external if key == "italian" else source
                actor, live = [table[f"{view}.{k}"][pop.select] for k in ("actor", "live")]
                current[key] = measure(actor, live, pop.votes, pop.y, pop.majority)
                if key == "italian":
                    current[key]["plurality"] = (live.argmax(1) == pop.votes.argmax(1)).astype(
                        float
                    )
    return out


def interval(point, draws):
    return {"value": float(point), "ci": np.percentile(draws, BOOT["percentiles"]).tolist()}


def comparisons(pairs, values, cohorts):
    rng = np.random.default_rng(BOOT["seed"])
    sampling = {key: Resampling(pop.actors, rng) for key, pop in cohorts.items()}
    out = {}
    for a, b in pairs:
        item = out[f"{a}-{b}"] = {}
        risk = []
        for key, tools in sampling.items():
            group = item[key] = {}
            for metric, first in values[a][key].items():
                delta = first - values[b][key][metric]
                point, draws = tools.draw(delta)
                group[metric] = interval(point, draws)
                if metric == "listener_ce":
                    scores = np.bincount(tools.group, weights=np.nan_to_num(delta))
                    group[metric]["actors_lower"] = int(np.count_nonzero(scores < 0))
                    group[metric]["actors_higher"] = int(np.count_nonzero(scores > 0))
                    if key != "italian":
                        risk.append((point, draws))
        item["source_risk"] = interval(
            *[np.mean(parts, axis=0) for parts in zip(*risk, strict=True)]
        )
    return out


def report():
    trial.check()
    if trial.votes.committed(trial.PREDICTIONS) != trial.seals():
        raise ValueError("Stored predictions unavailable")
    plan = trial.votes.committed(trial.DEV)
    cohort, files = populations()
    details = metrics(plan, cohort, files)
    arms = {}
    for name, corpora in details.items():
        arm, key = name.split(".")
        selection = plan[arm]["selection"]
        view = selection["grid"][selection["selected"][key]]["view"]
        depths = dict(zip(("early", "middle", "last"), plan[arm]["depths"], strict=True))
        arms[name] = {
            "view": view,
            "layers": depths["last" if view == "blend" else view],
            "parameters": plan[arm]["parameters_with_folded_head"][view],
        }
        for k, d in corpora.items():
            arms[name][k] = {m: float(np.nanmean(v)) for m, v in d.items()}
        arms[name]["source_risk"] = float(
            np.mean([arms[name][c]["listener_ce"] for c in ("cremad", "ravdess")])
        )
    return {
        "program": digest(Path(__file__)),
        "predictions": digest(trial.PREDICTIONS),
        "primary": SPEC["primary"],
        "protocol": digest(trial.PLAN),
        "samples": {
            k: {
                "n": len(c.y),
                "actors": len(set(c.actors)),
                "majority": int(c.majority.sum()),
                "named": int((c.votes.sum(1) > 0).sum()),
            }
            for k, c in cohort.items()
        },
        "arms": arms,
        "paired": comparisons(contrasts(plan), details, cohort),
    }


if __name__ == "__main__":
    trial.votes.write_once(trial.EXP / "depth_test.json", report())
