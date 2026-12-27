import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.special import logsumexp, softmax
from scipy.stats import spearmanr

from scripts import v6_affect_depth_score as depth
from scripts import v6_listener_inputs as inputs
from scripts import v6_listener_predict as predict
from scripts import v6_rav_ratings_score as ratings
from scripts.v6_cache import digest
from scripts.v6_italian_predict import seven
from scripts.v6_nv_hold import write_once

SPEC = predict.train.SPEC
POLICY = SPEC["analysis"]
DOMAINS = tuple(POLICY["tests"])
OUT = predict.LOCK.with_name("listener_growth_test.json")
GERMAN = {
    "anger": 0,
    "disgust": 1,
    "fear": 2,
    "happiness": 3,
    "neutral": 4,
    "sadness": 5,
    "boredom": -1,
}
CODES = {
    "W": "anger",
    "E": "disgust",
    "A": "fear",
    "F": "happiness",
    "N": "neutral",
    "T": "sadness",
    "L": "boredom",
}


def german_table(files, rows):
    index = {r["file"]: r for r in rows}
    if len(index) != len(rows) or len(files) != len(rows) or index.keys() != set(files):
        raise ValueError("Duplicate or omitted ambiguous recording")
    labels = []
    confidence = []
    for name in files:
        label = index[name]["emotion"]
        if label != CODES.get(Path(name).stem[5]):
            raise ValueError("Intended and released emotion do not match")
        labels.append(GERMAN[label])
        confidence.append(float(index[name]["emotion.confidence"]))
    return np.array(labels), np.array(confidence)


def german_metrics(actor, live, labels, confidence):
    n = len(labels)
    if (
        actor.shape != (n, 7)
        or live.shape != actor.shape
        or labels.shape != (n,)
        or labels.dtype.kind != "i"
        or labels.min() < -1
        or labels.max() >= 6
        or confidence.shape != (n,)
        or confidence.min() < 0
        or confidence.max() > 1
        or not np.isfinite(confidence).all()
        or not np.isfinite([actor, live]).all()
    ):
        raise ValueError("Invalid German reference or predictions")
    use = labels != -1
    logits = live[use].astype(np.float64, copy=True)
    row = np.arange(len(logits)), labels[use]
    intended = logits[row].copy()
    logits[row] = -np.inf
    odds = intended - logsumexp(logits, axis=1)
    prob = np.exp(-np.logaddexp(0.0, -odds))
    q = confidence[use]
    loss = q * np.logaddexp(0.0, -odds) + (1 - q) * np.logaddexp(0.0, odds)
    result = {"actor_accuracy": (actor.argmax(1) == labels).astype(float)}
    for key, values in (
        ("binary_ce", loss),
        ("absolute_error", np.abs(q - prob)),
        ("intended_probability", prob),
    ):
        result[key] = np.full(n, np.nan)
        result[key][use] = values
    return result


def calibration(confidence, agreement):
    if (
        confidence.shape != agreement.shape
        or confidence.ndim != 1
        or not len(confidence)
        or not np.isfinite([confidence, agreement]).all()
        or confidence.min() < 0
        or confidence.max() > 1
    ):
        raise ValueError("Invalid calibration scores")
    bins = np.minimum(9, (confidence * 10).astype(int))
    differences = np.bincount(bins, weights=confidence - agreement, minlength=10)
    return float(np.abs(differences).sum() / len(confidence))


def listener_metrics(actor, live, sample):
    scores = depth.measure(actor, live, sample.votes, sample.y, sample.majority)
    pred = live.argmax(1)
    target = sample.votes.argmax(1)
    neutral = sample.majority & (target == 4)
    scores["neutral_false_alarm"] = np.where(neutral, pred != 4, np.nan)
    eligible = np.isfinite(scores["top1_agreement"])
    ece = calibration(softmax(live[eligible], axis=1).max(1), scores["top1_agreement"][eligible])
    return scores, {"top_label_ece": ece}


def average(runs):
    if not runs or any(r.keys() != runs[0].keys() for r in runs):
        raise ValueError("Mismatched seed metrics")
    result = {}
    for key in runs[0]:
        values = np.stack([r[key] for r in runs])
        if np.isinf(values).any() or not np.all(np.isnan(values) == np.isnan(values[0])):
            raise ValueError("Coverage changed across seeds")
        result[key] = values.mean(0)
    return result


class Resample:
    def __init__(self, actors, rng, repeats):
        labels, self.codes = np.unique(actors, return_inverse=True)
        n = len(labels)
        self.draws = rng.multinomial(n, np.full(n, 1 / n), size=repeats).astype(float)

    def draw(self, values):
        if self.codes.shape != values.shape or np.isinf(values).any():
            raise ValueError("Malformed score vector")
        keep = np.isfinite(values)
        if not keep.any():
            raise ValueError("No eligible outcomes")
        counts = self.draws @ np.bincount(self.codes, weights=keep)
        totals = self.draws @ np.bincount(self.codes, weights=np.where(keep, values, 0.0))
        trials = np.divide(totals, counts, where=counts > 0, out=np.full_like(totals, np.nan))
        return float(values[keep].mean()), trials


def difference(delta, draws):
    valid = draws[np.isfinite(draws)]
    if not len(valid):
        raise ValueError("No valid paired draws")
    return {
        "delta": float(delta),
        "ci": np.quantile(valid, POLICY["quantiles"]).tolist(),
        "valid": len(valid),
    }


def contrasts(a, b, resampling):
    regions = {}
    pooled = {}
    for name, s in resampling.items():
        regions[name] = {}
        for k, first in a[name].items():
            other = b[name][k]
            if not np.array_equal(np.isnan(first), np.isnan(other)):
                raise ValueError("Outcome coverage differs")
            delta, trials = s.draw(first - other)
            regions[name][k] = difference(delta, trials)
            if name in DOMAINS:
                pooled.setdefault(k, []).append((delta, trials))
    regions["equal_domain"] = {}
    for k, parts in pooled.items():
        if len(parts) == len(DOMAINS):
            d, t = zip(*parts, strict=True)
            regions["equal_domain"][k] = difference(np.mean(d), np.mean(t, axis=0))
    return regions


def gate(change):
    return {
        "better_every_domain": all(change[k]["listener_ce"]["delta"] < 0 for k in DOMAINS),
        "paired_interval_below_zero": change["equal_domain"]["listener_ce"]["ci"][1] < 0,
        "retained_actor_accuracy": all(
            change[k]["actor_accuracy"]["delta"] >= -0.01 for k in DOMAINS
        ),
        "german_transfer": change["emodb"]["binary_ce"]["delta"] <= 0,
    }


def targets(panel):
    pops, files = depth.populations()
    names = {d: [r["id"] for r in ratings.held() if r["corpus"] == d] for d in DOMAINS[:2]}
    names["italian"] = [f for f, held in zip(files, pops["italian"].select, strict=True) if held]
    path, names["emodb"], layout, _ = inputs.additional()
    if any(inputs.italy.key(ids) != panel[k]["inputs"]["rows"] for k, ids in names.items()):
        raise ValueError("Changed output order")
    with ZipFile(path) as z:
        member = inputs.ARCHIVES[path.name][0] + "db.emotion.categories.ambiguous.csv"
        with z.open(member) as stream:
            labels, confidence = german_table(
                names["emodb"], list(csv.DictReader(io.TextIOWrapper(stream)))
            )
    actors = np.array([layout[name][0] for name in names["emodb"]])
    return pops, (labels, confidence, actors)


def rank_metrics(scores, actors, confidence):
    valid = np.isfinite(scores["binary_ce"])
    absolute = []
    ranks = []
    for speaker in np.unique(actors):
        keep = valid & (actors == speaker)
        p = scores["intended_probability"][keep]
        q = confidence[keep]
        absolute.append(scores["absolute_error"][keep].mean())
        if len(q) > 1 and np.ptp(p) > 0 and np.ptp(q) > 0:
            ranks.append(float(spearmanr(p, q).statistic))
    return {
        "speaker_macro_mae": float(np.mean(absolute)),
        "speakers_with_rank": len(ranks),
        "speaker_spearman": float(np.mean(ranks)) if ranks else None,
    }


def summarize(raw):
    summary = {k: {m: float(np.nanmean(v)) for m, v in row.items()} for k, row in raw.items()}
    summary["equal_domain"] = {
        k: float(np.mean([summary[d][k] for d in DOMAINS]))
        for k in summary[DOMAINS[0]]
        if all(k in summary[d] for d in DOMAINS)
    }
    return summary


def evaluate(root, pop, german, model):
    results = {}
    stats = {}
    for domain in inputs.COUNTS:
        with np.load(root / "held" / model / (domain + ".npz"), allow_pickle=False) as data:
            a, b = data["actor"], data["listener"]
        if domain in ("italian", "emodb"):
            a, b = seven(a), seven(b)
        if domain == "emodb":
            y, conf, who = german
            results[domain] = german_metrics(a, b, y, conf)
            stats[domain] = rank_metrics(results[domain], who, conf)
        else:
            sample = pop[domain]
            result, stats[domain] = listener_metrics(a, b, sample)
            if domain == "italian":
                result["plurality"] = (sample.votes.argmax(1) == b.argmax(1)).astype(float)
            if domain == "cremad":
                result["actor_six"] = (a[:, :6].argmax(1) == sample.y).astype(float)
            results[domain] = result
    return results, stats


def report():
    manifest = predict.verified()
    root = predict.train.ROOT / manifest["job"]
    panel = json.loads(inputs.LOCK.read_bytes())
    pop, german = targets(panel)
    models = {}
    summaries = {}
    groups = {}
    speakers = {k: v.actors for k, v in pop.items()} | {"emodb": german[2]}
    rng = np.random.default_rng(POLICY["seed"])
    samples = {k: Resample(actors, rng, POLICY["repeats"]) for k, actors in speakers.items()}
    for name in predict.names():
        raw, stats = evaluate(root, pop, german, name)
        models[name] = raw
        summaries[name] = {"metrics": summarize(raw), "auxiliary": stats}
        group = name.rsplit(".", 1)[0]
        groups.setdefault(group, []).append(name)
    averaged = {}
    for group, ids in groups.items():
        averaged[group] = {d: average([models[i][d] for i in ids]) for d in speakers}
    pairs = [
        SPEC["comparison"]["primary"],
        *SPEC["comparison"]["secondary"],
        *[[g, predict.BASE] for g in groups if g != predict.BASE],
    ]
    effects = {a + "-" + b: contrasts(averaged[a], averaged[b], samples) for a, b in pairs}
    selection = gate(effects["-".join(pairs[0])])
    cohort = {
        d: {
            "clips": len(s.y),
            "speakers": len(np.unique(s.actors)),
            "majority": int(s.majority.sum()),
            "neutral_majority": int((s.majority & (s.votes.argmax(1) == 4)).sum()),
            "named": int((s.votes.sum(1) > 0).sum()),
        }
        for d, s in pop.items()
    }
    cohort["emodb"] = {
        "clips": len(german[0]),
        "speakers": len(np.unique(german[2])),
        "matched_classes": int(np.sum(german[0] != -1)),
        "boredom": int(np.sum(german[0] == -1)),
    }
    return {
        "source": digest(predict.LOCK),
        "program": digest(Path(__file__)),
        "cohorts": cohort,
        "runs": summaries,
        "means": {k: summarize(v) for k, v in averaged.items()},
        "effects": effects,
        "criteria": selection,
        "research_candidate": all(selection.values()),
        "published_default": False,
    }


if __name__ == "__main__":
    write_once(OUT, report())
