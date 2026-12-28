import argparse
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path

import numpy as np
from scipy.special import log_softmax

from scripts import v6_listener_mix_eval as engine
from scripts import v6_listener_score as original
from scripts import v6_subesco_score as paired
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

SPEC = engine.held.SPEC
PRIMARY = SPEC["primary_arm"]
GATE = SPEC["gate"]
STATS = SPEC["statistics"]
SIX = tuple(sorted(SPEC["shemo"]["identifiers"].values()))


def pairs(rows, votes):
    if votes.shape != (len(rows), 7) or not np.allclose(votes.sum(1), 1) or (votes < 0).any():
        raise ValueError("Invalid listening panel")
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        if votes[i].max() > 0.5:
            groups[row.actor, row.sentence].append(i)
    label = votes.argmax(1)
    result = [
        (a, b, label[a], label[b])
        for group in groups.values()
        for a, b in combinations(group, 2)
        if label[a] != label[b]
    ]
    if not result:
        raise ValueError("No contrasts")
    return np.array(result, np.int64)


def albemo(rows, votes, pair, outputs):
    values = paired.measure(rows, votes, pair, outputs)
    requested = np.array([r.emotion for r in rows])
    live = outputs["listener"]
    values["requested_nll"] = -log_softmax(live.astype(float), axis=1)[
        np.arange(len(rows)), requested
    ]
    values["requested_accuracy"] = (live.argmax(1) == requested).astype(float)
    return values


def shemo(requested, outputs):
    if not np.isin(requested, SIX).all():
        raise ValueError("Invalid radio labels")
    q = outputs["listener"][:, SIX].astype(float)
    lp = log_softmax(q, axis=1)
    labels = np.searchsorted(SIX, requested)
    return {
        "accuracy": (q.argmax(1) == labels).astype(float),
        "requested_nll": -lp[np.arange(len(q)), labels],
    }


def exact_actor_p(delta, actors):
    labels, idx = np.unique(actors, return_inverse=True)
    if (
        len(labels) > 12
        or not len(labels)
        or delta.shape != idx.shape
        or not np.isfinite(delta).all()
    ):
        raise ValueError("Expected a complete small set of speakers")
    means = np.bincount(idx, weights=delta) / np.bincount(idx)
    signs = np.asarray(list(product((-1.0, 1.0), repeat=len(labels))))
    return float(np.mean(np.abs(signs @ means) >= abs(means.sum()) - 1e-12))


class SpeakerRecall:
    def __init__(self, actors, labels, classes, rng, repeats):
        who, i = np.unique(actors, return_inverse=True)
        n = len(who)
        if (
            labels.shape != i.shape
            or set(labels) != set(classes)
            or len(set(classes)) != len(classes)
        ):
            raise ValueError("Missing actor or category")
        self.k = len(classes)
        self.index = i * self.k + np.searchsorted(sorted(classes), labels)
        self.counts = np.bincount(self.index, minlength=n * self.k).reshape(n, self.k)
        self.draw = rng.multinomial(n, np.full(n, 1 / n), size=repeats).astype(float)
        draw_n = self.draw @ self.counts
        self.retain = (draw_n > 0).all(1)
        self.totals = draw_n[self.retain]
        if not self.retain.any():
            raise ValueError("No complete recall draws")

    def summarized(self, delta):
        if delta.shape != self.index.shape or not np.isfinite(delta).all():
            raise ValueError("Unpaired recall outcomes")
        hits = np.bincount(self.index, weights=delta, minlength=self.counts.size).reshape(
            self.counts.shape
        )
        recalls = hits.sum(0) / self.counts.sum(0)
        return hits, recalls

    def describe(self, values):
        _, by_class = self.summarized(values)
        return {"balanced_recall": float(by_class.mean()), "class_recall": by_class.tolist()}

    def difference(self, delta):
        scores, recalls = self.summarized(delta)
        trials = (self.draw @ scores)[self.retain] / self.totals
        return original.difference(recalls.mean(), trials.mean(1))


def effect(first, second, actors, cross, pair_cross, recall):
    output = {}
    for name, score in first.items():
        diff = score - second[name]
        draw = pair_cross if name.startswith("listener_pair_") else cross
        if isinstance(draw, paired.Crossed):
            output[name] = draw.difference(diff)
        else:
            output[name] = original.difference(*draw.draw(diff))
        if name == "listener_ce":
            output[name]["actor_p"] = exact_actor_p(diff, actors)
    key = "accuracy" if "accuracy" in first else "requested_accuracy"
    output["balanced_recall"] = recall.difference(first[key] - second[key])
    return output


def sensitivity(arrays, speakers, omitted):
    mask = ~np.isin(speakers, sorted(omitted))
    actors = speakers[mask]
    if not len(actors) or set(np.unique(speakers)) - set(actors) != set(omitted):
        raise ValueError("Unknown rating subgroup")
    bootstrap = original.Resample(actors, np.random.default_rng(STATS["seed"]), STATS["draws"])
    means = {}
    effects = {}
    for name, values in arrays.items():
        sample = {key: values[key][mask] for key in ("listener_ce", "majority_accuracy")}
        if any(not np.isfinite(x).any() for x in sample.values()):
            raise ValueError("Unscorable rating subset")
        means[name] = paired.summary(sample)
        if name != PRIMARY:
            effects[name] = {
                key: original.difference(*bootstrap.draw(arrays[PRIMARY][key][mask] - x))
                for key, x in sample.items()
            }
    return {
        "post_hoc": True,
        "rows": int(mask.sum()),
        "actors": len(np.unique(actors)),
        "strict": int(np.isfinite(arrays[PRIMARY]["majority_accuracy"][mask]).sum()),
        "means": means,
        "effects": effects,
    }


def analysis(language, rows, votes, record, rng, omitted=()):
    speakers = np.array([r.actor for r in rows])
    requested = np.array([r.emotion for r in rows])
    draws = STATS["draws"]
    if language == "albemo":
        pair = pairs(rows, votes)
        sentences = np.array([r.sentence for r in rows])
        cross = paired.Crossed(speakers, sentences, rng, draws)
        a = pair[:, 0]
        contrast = paired.Crossed(speakers[a], sentences[a], rng, draws)
        recall = SpeakerRecall(speakers, requested, range(7), rng, draws)
        base = {
            "strict": int((votes.max(1) > 0.5).sum()),
            "pairs": len(pair),
            "pair_actors": len(np.unique(speakers[a])),
        }
    elif language == "shemo":
        cross = original.Resample(speakers, rng, draws)
        contrast = None
        recall = SpeakerRecall(speakers, requested, SIX, rng, draws)
        base = {"order": list(SIX)}
    else:
        raise ValueError("Unknown evaluation dataset")
    per_seed = {}
    summary = {}
    arrays = {}

    def summarize(metrics):
        hit = "accuracy" if language == "shemo" else "requested_accuracy"
        return paired.summary(metrics) | recall.describe(metrics[hit])

    for arm, models in record["suite"].items():
        trials = []
        for name in models:
            outputs = engine.outputs(name, language, record)
            metrics = (
                albemo(rows, votes, pair, outputs)
                if language == "albemo"
                else shemo(requested, outputs)
            )
            per_seed[name] = summarize(metrics)
            trials.append(metrics)
        arrays[arm] = original.average(trials)
        summary[arm] = summarize(arrays[arm])
    deltas = {
        k: effect(arrays[PRIMARY], v, speakers, cross, contrast, recall)
        for k, v in arrays.items()
        if k != PRIMARY
    }
    if omitted:
        base["excluding_discrepancies"] = sensitivity(arrays, speakers, omitted)
    return base | {
        "rows": len(rows),
        "actors": len(np.unique(speakers)),
        "individual": per_seed,
        "means": summary,
        "effects": deltas,
    }


def maintenance(record):
    from scripts import v6_exits_score as previous

    baseline = GATE["maintenance"]["against"]
    old = committed(previous.RESULT)
    archived = engine.train.report.verified("wide")
    if archived["inputs"] != digest(engine.train.report.inputs.LOCK):
        raise ValueError("Maintenance cohort changed")
    panel = committed(engine.train.report.inputs.LOCK)
    population, _ = original.targets(panel)
    reference = old["means"][baseline]

    def ce(name, domain):
        out = engine.outputs(name, domain, record)
        a, b = out["actor"], out["listener"]
        if domain == "italian":
            a, b = original.seven(a), original.seven(b)
        return original.listener_metrics(a, b, population[domain])[0]["listener_ce"]

    summary = {}
    for model in SPEC["proposed"]:
        values = {}
        for domain in engine.MAINTENANCE:
            results = np.stack([ce(name, domain) for name in record["suite"][model]])
            if not np.all(np.isnan(results) == np.isnan(results[0])):
                raise ValueError("Changes in seed coverage")
            scores = np.nanmean(results, axis=1)
            values[domain] = {
                "listener_ce": float(scores.mean()),
                "reference": reference[domain]["listener_ce"],
                "by_seed": scores.tolist(),
            }
        equal = float(np.mean([v["listener_ce"] for v in values.values()]))
        before = float(np.mean([v["reference"] for v in values.values()]))
        summary[model] = {
            "domains": values,
            "equal_domain": equal,
            "reference": before,
            "delta": equal - before,
        }
    return {"against": baseline, "study": digest(previous.RESULT), "results": summary}


def gates(albanian, radio, retention):
    rule = GATE["each_primary"]
    primary = {}
    for name in SPEC["primary_comparisons"]:
        outcome = albanian["effects"][name]
        ce = outcome["listener_ce"]
        primary[name] = {
            "magnitude": ce["delta"] <= -rule["mean_nll_gain_min"],
            "actors": ce["actors"]["lower"] >= rule["actors_better_min"],
            "actor_bound": ce["ci"][1] < rule["actor_upper_below"],
            "sentence_bound": ce["crossed"]["ci"][1] < rule["crossed_upper_below"],
            "actor_test": ce["actor_p"] < rule["actor_p_below"],
            "majority": outcome["majority_accuracy"]["delta"]
            >= -rule["majority_loss_max_pp"] / 100,
        }
    rule = GATE["secondary"]
    secondary = {}
    for name in rule["against"]:
        uar = radio["effects"][name]["balanced_recall"]
        secondary[name] = {
            "magnitude": uar["delta"] >= rule["shemo_uar_gain_min_pp"] / 100,
            "lower": uar["ci"][0] > rule["shemo_ci_lower_above_pp"] / 100,
        }
    maintain = (
        retention["results"][PRIMARY]["delta"]
        <= GATE["maintenance"]["max_equal_domain_listener_ce_regression"]
    )
    passed = maintain and all(all(row.values()) for row in [*primary.values(), *secondary.values()])
    return {
        "primary": primary,
        "secondary": secondary,
        "maintenance": maintain,
        "passed": passed,
        "default_changed": False,
    }


def score(verify=False):
    from scripts import v6_listener_mix_ratings as ratings

    record = engine.verified()
    rows = engine.held.indices("albemo")
    p, audit = ratings.read(rows)
    if audit != committed(engine.held.AUDIT):
        raise ValueError("Changed listener labels")
    rng = np.random.default_rng(STATS["seed"])
    albanian = analysis("albemo", rows, p, record, rng, ratings.AFFECTED)
    radio = analysis("shemo", engine.held.indices("shemo"), None, record, rng)
    keep = maintenance(record)
    checks = gates(albanian, radio, keep)
    result = {
        "status": engine.held.DESIGN["status"],
        "primary_passed": False,
        "prediction_hash": digest(engine.held.PREDICTIONS),
        "rating_hash": digest(engine.held.AUDIT),
        "scoring": {
            p.name: digest(p)
            for p in map(
                Path,
                (
                    __file__,
                    ratings.__file__,
                    original.__file__,
                    paired.__file__,
                    original.depth.__file__,
                ),
            )
        },
        "primary": PRIMARY,
        "albemo": albanian,
        "shemo": radio,
        "maintenance": keep,
        "checks": checks,
    }
    if verify:
        if committed(engine.held.RESULT) != result:
            raise ValueError("Listener results changed")
    else:
        write_once(engine.held.RESULT, result)
    print(
        albanian["means"][PRIMARY]["listener_ce"],
        radio["means"][PRIMARY]["balanced_recall"],
        checks["passed"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    score(parser.parse_args().verify)
