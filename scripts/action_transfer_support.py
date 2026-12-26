import argparse
import hashlib
import json
import math
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import action_transfer_contour as c
import action_transfer_draft as draft
import action_transfer_exposure as ex
import action_transfer_readout as ro
import numpy as np
from action_transfer_audit import speakers
from action_transfer_icsi import digest
from action_transfer_stage import CACHE, PLAN, atomic, audio_path, identifier

RULES = PLAN.with_name("action_transfer_support.json")
SPEC = json.loads(RULES.read_text())
MODELS = {"duration_strength": ["strength"], "acoustic": ["strength", "raw", "rhythm", "edge"]}
FOLDER = CACHE / "support"
LOCK = FOLDER / "train.json"
RESULT = FOLDER / "development.json"


def provenance():
    return {
        "protocol": digest(RULES),
        "implementation": digest(Path(__file__)),
        "audit": digest(Path(ex.__file__)),
        "base_lock": SPEC["training_lock"],
        "base": c.fingerprints(),
    }


def trigger_strength(clock, trace, keys):
    widths = c.burst_ms(clock) // draft.FRAME_MS
    result = np.empty((len(keys), 3), np.float32)
    result[:, 0] = clock[:, 0]
    for i, ((channel, cut), width) in enumerate(zip(keys, widths, strict=True)):
        end = cut // draft.FRAME_MS - draft.QUIET
        if (
            channel < 0
            or channel >= trace.shape[0]
            or end < width
            or end > trace.shape[1]
            or cut % draft.FRAME_MS
        ):
            raise ValueError("Unusable trigger")
        past = trace[channel, end - width : end]
        result[i, 1] = past.mean() / 200
        result[i, 2] = past.max() / 200
    return result


def allocation(scored_sources, all_sources, expected):
    fold = c.split(scored_sources)
    if identifier(fold.tolist()) != expected:
        raise ValueError("Changed scored training folds")
    lookup = dict(zip(scored_sources, fold, strict=True))
    for source in set(all_sources) - set(lookup):
        lookup[source] = int(hashlib.sha256(("support-unmatched:" + source).encode()).hexdigest(), 16) % 5
    return np.array([lookup[key] for key in all_sources])


def retention_floor(scores, positive, fraction):
    if (
        len(scores) != len(positive)
        or not positive.any()
        or not 0 < fraction <= 1
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Invalid retention sample")
    values = scores[positive]
    needed = math.ceil(fraction * len(values))
    return float(np.partition(values, -needed)[-needed])


@dataclass
class AllGates:
    features: dict
    source: np.ndarray
    observed: np.ndarray
    uncensored: np.ndarray
    signals: list
    population: np.ndarray
    base_scores: np.ndarray
    seconds: float
    keys: str

    def blocks(self, name, idx):
        return [self.features[key][idx] for key in MODELS[name]]


def collect(rows, base=None):
    if rows.part not in ("train", "dev") or (base is None) != (rows.part == "train"):
        raise ValueError("Only validation may score the full deployment policy")
    signals = []
    sources = []
    matched = []
    people = []
    base_scores = []
    clock_ok = []
    identities = []
    groups = {k: [] for k in MODELS["acoustic"]}
    seconds = 0.0
    for row, keys, indices in zip(rows.rows, rows.clip_ids, rows.selections, strict=True):
        labels = json.loads(audio_path(row).with_suffix(".labels").read_text())
        seconds += labels["samples"] * labels["channels"] / draft.RATE
        if not len(keys):
            continue
        data, trace = ex.verified_inputs(row, keys, base is not None)
        data["strength"] = trigger_strength(data["clock"], trace, keys)
        for block, parts in groups.items():
            parts.append(data[block])
        if base is not None:
            base_scores.append(base.scores(c.design(SPEC["base"], data, np.arange(len(keys)))))
            signals.extend(ex.followup(labels["spans"], ch, cut, trace) for ch, cut in keys.tolist())
            actors = speakers(labels["spans"], labels["channels"])
            people.extend(actors[ch] for ch in keys[indices, 0])
        observed = np.zeros(len(keys), bool)
        observed[indices] = True
        matched.append(observed)
        clock_ok.append(keys[:, 1] + ro.HORIZON <= labels["samples"] * 1000 // draft.RATE)
        sources.extend([row["source"]] * len(keys))
        identities.extend([row["audio"], ch, cut] for ch, cut in keys.tolist())
    active = np.concatenate(matched)
    uncensored = np.concatenate(clock_ok)
    source = np.array(sources)
    if (
        np.any(active & ~uncensored)
        or not np.array_equal(source[active], rows.source)
        or len(active) != rows.report["gates"]
    ):
        raise ValueError("Lost aligned decisions")
    features = {k: np.concatenate(v) for k, v in groups.items()}
    if any(not np.isfinite(x).all() or len(x) != len(active) for x in features.values()):
        raise ValueError("Unexpected acoustic support shape")
    return AllGates(
        features,
        source,
        active,
        uncensored,
        signals,
        np.array(people),
        np.concatenate(base_scores) if base_scores else np.empty(0),
        seconds,
        identifier(identities),
    )


def fit(all_gates, name, index):
    target = all_gates.observed[index]
    if np.any(~all_gates.uncensored[index]) or not 0 < target.sum() < len(target):
        raise ValueError("Invalid support training population")
    norm, weight, bias, iters = ro.fit_head(all_gates.blocks(name, index), target)
    weight = weight / norm.scale
    return c.Linear(weight[None, :], np.array([bias - norm.center @ weight]), np.array([iters]))


def estimate(name, gates, fold, original_true):
    start = time.monotonic()
    pred = np.full(len(fold), np.nan)
    for split in np.unique(fold):
        inside = np.flatnonzero((fold != split) & gates.uncensored)
        outside = np.flatnonzero(fold == split)
        if set(gates.source[inside]) & set(gates.source[outside]):
            raise ValueError("Training session overlap")
        model = fit(gates, name, inside)
        pred[outside] = model.scores(gates.blocks(name, outside))
    floor = retention_floor(pred[gates.observed], original_true, SPEC["keep_training"])
    accepted = pred >= floor
    eligible = gates.uncensored
    final = fit(gates, name, np.flatnonzero(eligible))
    path = FOLDER / (name + ".npz")
    draft.save(path, gates.keys, prediction=pred, **final.arrays())
    return {
        "floor": floor,
        "head_sha256": digest(path),
        "width": int(final.weight.size),
        "observability_auc": ro.auc(gates.observed[eligible], pred[eligible]),
        "scored_support": ro.share(accepted, gates.observed),
        "unscored_support": ro.share(accepted, ~gates.observed),
        "retained_true_launches": ro.share(accepted[gates.observed], original_true),
        "iterations": int(final.iterations[0]),
        "seconds": round(time.monotonic() - start, 4),
    }


def select():
    if LOCK.exists():
        raise ValueError("Support model already locked")
    started = time.monotonic()
    frozen = provenance()
    config, _ = c.read_selection(SPEC["training_lock"])
    if config["selected"] != SPEC["base"]:
        raise ValueError("Wrong base")
    records = ro.decisions("train")
    if (
        records.report["decision_digest"] != config["data"]["decision_digest"]
        or records.report["label_digest"] != config["data"]["label_digest"]
    ):
        raise ValueError("Changed training population")
    with np.load(c.OUT / (config["selected"] + ".npz"), allow_pickle=False) as inputs:
        original = ro.launch(inputs["out_of_fold"], config["results"][config["selected"]]["cut"])
    gates = collect(records)
    fold = allocation(records.source, gates.source, config["fold_sha256"])
    if identifier(fold[gates.observed].tolist()) != config["fold_sha256"]:
        raise ValueError("Changed aligned training fold assignment")
    results = {name: estimate(name, gates, fold, original & records.safe) for name in MODELS}
    if frozen != provenance():
        raise ValueError("Implementation changed")
    atomic(
        LOCK,
        {
            "provenance": frozen,
            "ended_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "train": records.report,
            "all_gate_digest": gates.keys,
            "sources": len(set(gates.source)),
            "uncensored": int(gates.uncensored.sum()),
            "fold_sha256": identifier(fold.tolist()),
            "results": results,
            "seconds": round(time.monotonic() - started, 4),
        },
    )
    print("support_locked", digest(LOCK), flush=True)


def load(expected):
    if not expected or digest(LOCK) != expected:
        raise ValueError("Bad support lock")
    record = json.loads(LOCK.read_text())
    if record["provenance"] != provenance() or set(record["results"]) != set(MODELS):
        raise ValueError("Different support protocol")
    models = {}
    for name, metadata in record["results"].items():
        path = FOLDER / (name + ".npz")
        if digest(path) != metadata["head_sha256"]:
            raise ValueError("Support weights changed")
        with np.load(path, allow_pickle=False) as values:
            models[name] = c.Linear(values["weight"], values["bias"], values["iterations"])
    return record, models


def evaluate(records, gates, scores, issued):
    seen = gates.observed
    table = ex.tally(gates.signals, seen, records.safe, issued, gates.seconds)
    table["coverage"] = ro.share(issued[seen], records.safe)
    table["fpr"] = ro.share(issued[seen], ~records.safe)
    table["labeled_tracks"] = ex.by_track(
        gates.population, records.safe, gates.base_scores[seen], issued[seen]
    )
    for stratum in table["labeled_tracks"].values():
        stratum["base_auc"] = stratum.pop("auc")
    if scores is not None:
        valid = gates.uncensored
        table["observability_auc"] = ro.auc(seen[valid], scores[valid])
    return table


def summarize(original, issued, gates, safe, groups, weights, samples=None):
    if np.any(issued & ~original):
        raise ValueError("Support gate expanded launches")
    populations = {
        "retained_true": np.zeros(len(issued), bool),
        "retained_known_false": np.zeros(len(issued), bool),
        "retained_unscored": ~gates.observed,
        "retained_unscored_ongoing": np.array([s.get("manual_ongoing", False) for s in gates.signals])
        & ~gates.observed,
    }
    populations["retained_true"][gates.observed] = safe
    populations["retained_known_false"][gates.observed] = ~safe
    result = {}
    for key, population in populations.items():
        base = original & population
        keep = base & issued
        denominator = weights @ np.array([base[group].sum() for group in groups])
        numerator = weights @ np.array([keep[group].sum() for group in groups])
        valid = denominator > 0
        fractions = numerator[valid] / denominator[valid]
        if samples is not None:
            samples[key] = fractions
        result[key] = {
            "before": int(base.sum()),
            "after": int(keep.sum()),
            "fraction": ro.ratio(keep.sum(), base.sum()),
            "paired_95": ro.interval(fractions) if valid.any() else None,
        }
    return result


def validate(expected):
    started = time.monotonic()
    locked, models = load(expected)
    choices, base_models = c.read_selection(SPEC["training_lock"])
    if digest(c.HOLD) != SPEC["original_validation"] or digest(ex.TARGET) != SPEC["exposure"]:
        raise ValueError("Initial validation missing or changed")
    ref = json.loads(c.HOLD.read_text())
    before = json.loads(ex.TARGET.read_text())
    records = ro.decisions("dev")
    for key in ("label_digest", "decision_digest"):
        if records.report[key] != ref["data"][key]:
            raise ValueError("Validation cases changed")
    name = SPEC["base"]
    gates = collect(records, base_models[name])
    path = c.OUT / "development.npz"
    if digest(path) != ref["scores_sha256"]:
        raise ValueError("Changed previous scores")
    with np.load(path, allow_pickle=False) as data:
        if not np.allclose(gates.base_scores[gates.observed], data[name], atol=1e-6, rtol=1e-6):
            raise ValueError("Initial predictions did not replicate")
        gates.base_scores[gates.observed] = data[name]
    original = ro.launch(gates.base_scores, choices["results"][name]["cut"])
    tables = {"original": evaluate(records, gates, None, original)}
    for field in ("launched", "known_false", "launched_unscored", "observations_unscored"):
        if tables["original"][field] != before["metrics"][name]["frozen"][field]:
            raise ValueError("Initial exposure mismatch")
    groups = ro.groups(gates.source)
    k = len(groups)
    weights = (
        np.random.default_rng(SPEC["seed"])
        .multinomial(k, np.full(k, 1 / k), size=SPEC["draws"])
        .astype(float)
    )
    predictions = {"base": gates.base_scores}
    draws = {}
    for arm, model in models.items():
        scores = model.scores(gates.blocks(arm, np.arange(len(original))))
        if not np.isfinite(scores).all():
            raise ValueError("Invalid support score")
        issued = original & (scores >= locked["results"][arm]["floor"])
        tables[arm] = evaluate(records, gates, scores, issued)
        draws[arm] = {}
        tables[arm]["retention"] = summarize(
            original, issued, gates, records.safe, groups, weights, draws[arm]
        )
        tables[arm]["meets_retention_and_risk"] = bool(
            tables[arm]["retention"]["retained_true"]["fraction"] >= SPEC["keep_dev"]
            and tables[arm]["fpr"]["rate"] <= SPEC["max_false_rate"]
            and tables[arm]["launched_unscored"] < tables["original"]["launched_unscored"]
        )
        predictions[arm] = scores
    primary, control = SPEC["primary"], SPEC["control"]
    paired = {}
    for key, values in draws[primary].items():
        if values.size:
            paired[key] = {
                "delta": tables[primary]["retention"][key]["fraction"]
                - tables[control]["retention"][key]["fraction"],
                "paired_95": ro.interval(values - draws[control][key]),
            }
    saved = FOLDER / "dev_scores.npz"
    draft.save(saved, gates.keys, **predictions)
    atomic(
        RESULT,
        {
            "ended_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "lock_sha256": expected,
            "all_gate_digest": gates.keys,
            "sources": k,
            "uncensored": int(gates.uncensored.sum()),
            "data": records.report,
            "tables": tables,
            "acoustic_minus_duration_strength": paired,
            "seconds": round(time.monotonic() - started, 4),
            "scores_sha256": digest(saved),
        },
    )
    print("support_validated", digest(RESULT), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    command = parser.add_subparsers(dest="step", required=True)
    command.add_parser("select")
    check = command.add_parser("validate")
    check.add_argument("--lock", required=True)
    args = parser.parse_args()
    if args.step == "select":
        select()
    else:
        validate(args.lock)
