import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.special import log_softmax

from scripts import v6_listener_score as metrics
from scripts import v6_reference_fit as fit
from scripts import v6_reference_vectors as source
from scripts.v6_cache import cached, digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed

PLAN = source.DESIGN["analysis"]
DOMAINS = source.SET["sources"]
CONDITIONS = source.DESIGN["conditions"]
PRED = source.PLAN.with_name("listener_reference_predictions.json")
OUT = source.PLAN.with_name("listener_reference_test.json")


def check_predictions(scores, history):
    if (
        scores.shape != (len(CONDITIONS), *history.shape[:2], 8)
        or not np.isfinite(scores).all()
        or history.ndim != 3
    ):
        raise ValueError("Malformed listener predictions")
    predictions = dict(zip(CONDITIONS, scores, strict=True))
    start = (history < 0).all(-1)
    empty = predictions["empty"]
    for name in ("self", "foreign"):
        if not np.array_equal(predictions[name][start], empty[start]):
            raise ValueError("Changed predictions before past speech")
    for name in ("baseline", "empty", "repeated_current"):
        if not np.all(predictions[name] == predictions[name][:1]):
            raise ValueError("History affected a static control")


def compute(x, part, arm, selected):
    rows = []
    stamp = selected["inputs"]
    if stamp != fit.receipt(arm):
        raise ValueError("Different fitted data")
    for i, seed in enumerate(fit.CFG["seeds"]):
        heads = {}
        for name in fit.CFG["network"]:
            path, meta = fit.case(arm, seed, name, stamp)
            head = fit.restore(path, meta, name)
            if head.stats != selected["heads"][name][i]:
                raise ValueError("Changed calibration weights")
            heads[name] = head
        h = heads["relative"]
        times = len(part["self"])
        groups = {
            "baseline": [fit.predict(heads["current_only"], x)] * times,
            "self": [fit.predict(h, x, t) for t in part["self"]],
            "foreign": [fit.predict(h, x, t) for t in part["foreign"]],
            "empty": [fit.predict(h, x)] * times,
            "repeated_current": [fit.predict(h, x, stress=True)] * times,
        }
        states = np.stack([torch.stack(groups[name]).numpy() for name in CONDITIONS])
        check_predictions(states, part["self"])
        rows.append(states)
    return np.stack(rows)


def path_for(arm, domain):
    return source.ROOT / "predictions" / f"{arm}.{domain}.npz"


def inputs(parts):
    return {
        "fit": digest(source.FIT),
        "reader": digest(Path(__file__)),
        "listener_metric": digest(Path(metrics.__file__)),
        "actor_metric": digest(Path(metrics.depth.__file__)),
        "trajectory": source.prior.identity(parts),
    }


def predictions(parts, build=False):
    selected = committed(source.FIT)
    if selected != fit.development_scores():
        raise ValueError("Changed development selection")
    stamp = inputs(parts)
    table = {}
    for arm in source.ARM:
        table[arm] = {}
        for d in DOMAINS:
            x = source.read(arm, d)
            path = path_for(arm, d)
            meta = dict(stamp, domain=d, arm=arm, vectors=digest(source.path_for(arm, d)))
            if build and not path.exists():
                save(path, meta, {"logits": compute(x, parts[d], arm, selected[arm])})
            if not cached(path, meta):
                raise ValueError("Unverified held predictions")
            with np.load(path, allow_pickle=False) as record:
                raw = record["logits"]
            if (
                raw.dtype != np.float32
                or len(raw) != len(fit.CFG["seeds"])
                or len(x) != len(parts[d]["actors"])
            ):
                raise ValueError("Missing or extra predictions")
            for seed_predictions in raw:
                check_predictions(seed_predictions, parts[d]["self"])
            table[arm][d] = {
                "vectors": meta["vectors"],
                "sha": digest(path),
                "shape": list(raw.shape),
            }
    return stamp | {"arrays": table}


def measure(domain, pop, raw):
    if raw.shape != (len(pop.votes), 8) or not np.isfinite(raw).all():
        raise ValueError("Invalid eight-class readout")
    unrestricted = raw.astype(np.float64)
    y = pop.votes
    if domain == "italian":
        z = metrics.seven(unrestricted)
        labels = np.zeros_like(unrestricted)
        labels[:, [0, 1, 2, 3, 4, 5, 7]] = y
    elif domain == "cremad":
        if y.shape != raw.shape or (y[:, 6:] != 0).any():
            raise ValueError("Invisible English label")
        z = unrestricted.copy()
        z[:, 6:] = z.min(axis=1, keepdims=True) - 1000
        labels = y
    elif domain == "ravdess":
        z = unrestricted
        labels = y
    else:
        raise ValueError("Unsupported listening panel")
    result = metrics.depth.measure(z, z, y, pop.y, pop.majority)
    result.pop("actor_accuracy")
    valid = labels.sum(1) > 0
    target = labels / np.where(valid, labels.sum(1), 1)[:, None]
    result["eight_class_listener_ce"] = np.where(
        valid, -(target * log_softmax(unrestricted, axis=1)).sum(1), np.nan
    )
    result["plurality_with_argmax_ties"] = np.where(valid, z.argmax(1) == y.argmax(1), np.nan)
    return result


def cases(history, pop):
    size = (history >= 0).sum(axis=-1)
    last = history[np.arange(len(size))[:, None], np.arange(size.shape[1]), np.maximum(size - 1, 0)]
    valid = (size > 0) & pop.majority & pop.majority[last]
    choices = pop.votes.argmax(1)
    changed = choices != choices[last]
    return {
        "first": size == 0,
        "second_to_fifth": (size > 0) & (size < 5),
        "sixth_or_later": size >= 5,
        "majority_switch": valid & changed,
        "majority_stable": valid & ~changed,
    }


def conditional(values, selected):
    if (
        values.shape != selected.shape
        or selected.dtype.kind != "b"
        or selected.ndim != 2
        or np.isinf(values).any()
    ):
        raise ValueError("Coverage differs over ordering")
    keep = selected & np.isfinite(values)
    counts = keep.sum(0)
    return np.divide(
        np.where(keep, values, 0).sum(0),
        counts,
        out=np.full(counts.shape, np.nan),
        where=counts > 0,
    )


def average(values):
    return float(np.nanmean(values)) if np.isfinite(values).any() else None


def reduce_predictions(domain, pop, history, logits):
    if logits.ndim != 4 or logits.shape[1:3] != history.shape[:2] or not len(logits):
        raise ValueError("Unmatched order or evaluation")
    by_order = [
        metrics.average([measure(domain, pop, row) for row in draw])
        for draw in logits.swapaxes(0, 1)
    ]
    result = metrics.average(by_order)
    counts = {}
    ce = np.stack([row["listener_ce"] for row in by_order])
    acc = np.stack([row["majority_accuracy"] for row in by_order])
    for name, mask in cases(history, pop).items():
        value = conditional(acc, mask)
        cost = conditional(ce, mask)
        counts[name] = {
            "eligible": int(mask.sum()),
            "ce": average(cost),
            "accuracy": average(value),
            "rated_clips": int(np.isfinite(cost).sum()),
            "majority_clips": int(np.isfinite(value).sum()),
        }
        if name == "majority_switch":
            result["switch_accuracy"] = value
            result["switch_listener_ce"] = cost
    counts["orders"] = np.nanmean(ce, axis=1).tolist()
    return result, counts


def gate(compare, stress):
    rule = PLAN["gate"]
    baseline = compare["ordered.baseline"]
    primary = [m["equal_domain"]["listener_ce"] for m in compare.values()]
    return {
        "coverage": set(compare) == set(PLAN["contrasts"]) and set(stress) == set(DOMAINS),
        "prior": baseline["equal_domain"]["listener_ce"]["delta"] <= -rule["history_min_ce_gain"],
        "capacity": all(
            compare[other]["equal_domain"]["listener_ce"]["delta"] <= -rule["capacity_min_ce_gain"]
            for other in PLAN["contrasts"]
            if not other.startswith("ordered.")
        ),
        "paired_upper": all(row["ci"][1] < 0 for row in primary),
        "all_improve": all(baseline[d]["listener_ce"]["delta"] < 0 for d in DOMAINS),
        "majority": all(
            baseline[d]["majority_accuracy"]["delta"] >= rule["majority_min_change"]
            for d in DOMAINS
        ),
        "switch": all(
            baseline[d]["switch_accuracy"]["delta"] >= rule["switch_min_change"] for d in DOMAINS
        ),
        "repeat": all(stress[d] <= rule["repeat_ce_max_penalty"] for d in DOMAINS),
    }


def report():
    parts = source.prior.panel(False)
    pin = committed(PRED)
    if predictions(parts) != pin:
        raise ValueError("Held forecasts changed")
    pop, _ = metrics.depth.populations()
    rng = np.random.default_rng(PLAN["seed"])
    bootstrap = {}
    for d in DOMAINS:
        if not np.array_equal(pop[d].actors.astype(str), parts[d]["actors"]):
            raise ValueError("Different speaker order")
        bootstrap[d] = metrics.Resample(pop[d].actors, rng, PLAN["repeats"])
    raw = {}
    diagnostic = {}
    for arm in source.ARM:
        for d in DOMAINS:
            path = path_for(arm, d)
            if digest(path) != pin["arrays"][arm][d]["sha"]:
                raise ValueError("Changed forecasts")
            with np.load(path, allow_pickle=False) as record:
                logits = record["logits"]
            for name, block in zip(CONDITIONS, logits.swapaxes(0, 1), strict=True):
                tag = f"{arm}.{name}"
                result, views = reduce_predictions(d, pop[d], parts[d]["self"], block)
                raw.setdefault(tag, {})[d] = result
                diagnostic.setdefault(tag, {})[d] = views
    main = raw[PLAN["primary"]]
    comparisons = {
        name: metrics.contrasts(main, raw[name], bootstrap) for name in PLAN["contrasts"]
    }
    repeat = metrics.contrasts(raw["ordered.repeated_current"], raw["ordered.baseline"], bootstrap)
    stress = {k: repeat[k]["listener_ce"]["delta"] for k in DOMAINS}
    passed = gate(comparisons, stress)
    return {
        "packet": digest(PRED),
        "support": pin["trajectory"],
        "comparisons": comparisons,
        "repeat_minus_baseline": repeat,
        "scores": {k: metrics.summarize(v) for k, v in raw.items()},
        "stress": diagnostic,
        "criteria": passed,
        "passed": all(passed.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["freeze", "replay", "score", "verify"])
    args = cli.parse_args()
    if args.stage in ("freeze", "replay"):
        if args.stage == "freeze" and PRED.exists():
            raise ValueError("Predictions sealed")
        records = predictions(source.prior.panel(False), build=args.stage == "freeze")
        if args.stage == "freeze":
            write_once(PRED, records)
        elif records != committed(PRED):
            raise ValueError("Prediction receipt changed")
        print(len(records["arrays"]), records["arrays"]["ordered"]["cremad"]["shape"])
    else:
        table = report()
        if args.stage == "score":
            write_once(OUT, table)
        elif table != committed(OUT):
            raise ValueError("Result changed")
        print(table["criteria"])
