import json
import platform
from collections import Counter, defaultdict
from importlib.metadata import version
from math import fsum, sqrt
from time import perf_counter_ns

from reasoning_gap_data import (
    CLOCK,
    ROOT,
    atomic,
    checked,
    digest,
    fingerprint,
    manifest,
    require,
    write_json,
)
from reasoning_gap_external_data import RESULT as PRIOR_RESULT
from reasoning_gap_external_data import committed
from reasoning_gap_external_metric import distribution, observe, summarize
from reasoning_gap_external_score import references
from reasoning_gap_external_store import check_scripts
from reasoning_gap_fusion import (
    ARMS,
    NEW,
    PRIMARY,
    PRIOR,
    SPEC,
    TUNED,
    WAITS,
    calibrated,
    decide,
    partition,
    predict,
)
from reasoning_gap_fusion_data import (
    CACHE,
    FOLDS,
    PLAN,
    PREDICTIONS,
    RESULT,
    TRANSFER,
    examples,
    origins,
    population,
    split,
    training_references,
)

FOLD_PATH = CACHE / "folds.json"
MODEL_PATH = CACHE / "models.json"
OUTPUT_PATH = CACHE / "waits.json"
OUTPUTS = (FOLD_PATH, MODEL_PATH, OUTPUT_PATH)
COMPARATORS = (SPEC["test"]["main_comparator"], *SPEC["test"]["additional_comparators"])


def provenance():
    scripts = ROOT / "scripts"
    paths = [
        scripts / f"reasoning_gap_{name}.py"
        for name in (
            "data",
            "trigger",
            "external_data",
            "external_score",
            "external_store",
            "external_metric",
        )
    ]
    paths.extend(scripts.glob("reasoning_gap_fusion*.py"))
    paths.extend((ROOT / "tests").glob("test_reasoning_gap_fusion*.py"))
    record = {
        "plan": digest(PLAN),
        "scripts": manifest(paths),
        "packages": {pkg: version(pkg) for pkg in ("numpy", "pyarrow")},
        "python": platform.python_version(),
    }
    check_scripts(record)
    return record


def save(path, values):
    atomic(
        path,
        lambda f: f.write(
            (
                json.dumps(
                    values, sort_keys=True, separators=(",", ":"), allow_nan=False
                )
                + "\n"
            ).encode()
        ),
    )


def choice(model):
    if model is None:
        return "fixed_608_fallback"
    if "thresholds" in model:
        return model["thresholds"]
    return model["price"]


def fold_receipt(train, valid, assignment, models):
    return {
        "train_rows": len(train),
        "test_rows": len(valid),
        "train_components": len({assignment[k][1] for k in train}),
        "train_sha256": fingerprint(train),
        "test_sha256": fingerprint(valid),
        "choices": {name: choice(model) for name, model in models.items()},
        "models_sha256": fingerprint(models),
    }


def lock():
    record = provenance()
    clips, data = examples()
    table = origins(clips)
    assignment = split(table, data)
    population_info = population(assignment)
    save(FOLD_PATH, assignment)
    refs = training_references(clips, table)
    del table
    weights, outputs, folds = {}, {}, {}
    for held in (*FOLDS, TRANSFER):
        train, valid = partition(assignment, held)
        models = calibrated(data, {k: refs[k] for k in train}, assignment, train)
        weights[str(held)] = models
        folds[str(held)] = fold_receipt(train, valid, assignment, models)
        for key in valid:
            require(key not in outputs, "Duplicate prediction")
            outputs[key] = predict(data[key], models)
    require(outputs.keys() == data.keys(), "Incomplete lock")
    save(MODEL_PATH, weights)
    save(OUTPUT_PATH, outputs)
    evidence = {
        "provenance": record,
        "cache": manifest(OUTPUTS),
        "population": population_info,
        "folds": folds,
        "n_predicted": len(outputs),
        "candidate_count": sum(len(row.features) for row in data.values()),
        "arms": ARMS,
        "training_references": "general_only",
        "transfer_references_opened_in_fit": False,
    }
    write_json(PREDICTIONS, evidence)
    print(
        json.dumps({"lock": digest(PREDICTIONS), "population": population_info}),
        flush=True,
    )


def locked():
    record = committed(PREDICTIONS)
    require(
        record["cache"] == manifest(OUTPUTS)
        and record["provenance"] == provenance()
        and record["arms"] == list(ARMS),
        "Changed locked files",
    )
    assignment, models, predictions = (json.loads(p.read_bytes()) for p in OUTPUTS)
    clips, data = examples({k: v[PRIMARY] for k, v in predictions.items()})
    require(
        assignment == split(origins(clips), data)
        and population(assignment) == record["population"]
        and predictions.keys() == data.keys(),
        "Assignment or coverage mismatch",
    )
    for held in (*FOLDS, TRANSFER):
        train, valid = partition(assignment, held)
        require(
            record["folds"][str(held)]
            == fold_receipt(train, valid, assignment, models[str(held)]),
            "Fold provenance changed",
        )
    seen = {}
    for key, row in data.items():
        pred = predictions[key]
        require(
            set(pred) == set(NEW)
            and all(
                len(w) == len(row.features) and set(w) <= set(WAITS)
                for w in pred.values()
            ),
            "Invalid deadline list",
        )
        require(
            row.schedule(row.trace.waits["fixed_608"])
            == row.trace.releases["fixed_608"],
            "Cancellation mismatch",
        )
        require(
            pred == seen.setdefault(row.pcm, pred), "Duplicate PCM decisions differ"
        )
    return clips, data, assignment, predictions, models


def subsets(data, assignment):
    groups = defaultdict(list)
    pcm = set()
    for key, row in data.items():
        _, _, cohort, flags = assignment[key]
        groups[cohort].append(key)
        if cohort not in ("general", "fdb"):
            groups["transfer"].append(key)
            if not flags:
                groups["primary"].append(key)
                groups["primary_" + cohort].append(key)
                if row.pcm not in pcm:
                    groups["primary_unique_pcm"].append(key)
                    pcm.add(row.pcm)
    return groups


def cluster_delta(items):
    if not items:
        return {"n": 0}
    delta = fsum(x for _, x in items) / len(items)
    totals = defaultdict(float)
    for group, x in items:
        totals[group] += x - delta
    n = len(totals)
    spread = (
        1.96 * sqrt(n / (n - 1) * fsum(t * t for t in totals.values())) / len(items)
        if n > 1
        else None
    )
    return {
        "n": len(items),
        "groups": n,
        "mean": delta,
        "ci95": [delta - spread, delta + spread] if spread is not None else None,
        "more": sum(x > 0 for _, x in items),
        "less": sum(x < 0 for _, x in items),
    }


def contrast(assignment, keys, left, right):
    pairs = [
        (assignment[k][1], a, b) for k, a, b in zip(keys, left, right, strict=True)
    ]
    return {
        "premature_pp": cluster_delta(
            [(g, 100 * (a.before - b.before)) for g, a, b in pairs]
        ),
        "clean_pp": cluster_delta(
            [(g, 100 * (a.clean - b.clean)) for g, a, b in pairs]
        ),
        "capped_ms": cluster_delta(
            [(g, a.cost - b.cost) for g, a, b in pairs if a.end]
        ),
        "missed_pp": cluster_delta(
            [
                (g, 100 * ((a.delay is None) - (b.delay is None)))
                for g, a, b in pairs
                if a.end
            ]
        ),
    }


def evaluate(arm, key, data, refs, predictions, padded=False, minimum=0):
    row, ref = data[key], refs[key]
    if arm in PRIOR:
        require(minimum == 0, "Unmodified reference arm expected")
        release = row.trace.releases[arm]
    else:
        release = row.schedule(max(minimum, d) for d in predictions[key][arm])
    return observe(ref, release, row.trace.checks(arm), padded or ref.primary_postroll)


def summary(items):
    stats = summarize(items)
    return {
        "premature": stats["premature_rows"],
        "off_span": stats["off_span_premature_rows"],
        "failed_holds": stats["failed_holds"],
        "missed": stats["missed_ends"],
        "absent_end_check": stats["no_end_check"],
        "clean": stats["clean_by_1600"],
        "clean_ends": stats["clean_ends_by_1600"],
        "capped_ms": stats["mean_capped_ms"],
        "successful_p95_ms": stats["time_to_first_end_release_ms"].get("p95"),
    }


def summaries(name, keys, data, refs, predictions, assignment, prior):
    observations = {
        arm: [evaluate(arm, k, data, refs, predictions) for k in keys] for arm in ARMS
    }
    result = {
        "rows": len(keys),
        "groups": len({assignment[k][1] for k in keys}),
        "holds": sum(len(refs[k].holds) for k in keys),
        "ends": sum(refs[k].end is not None for k in keys),
        "no_original_common_check": sum(
            not any(t <= data[k].duration for t in data[k].trace.shared) for k in keys
        ),
        "common_checks_original": sum(
            t <= data[k].duration for k in keys for t in data[k].trace.shared
        ),
        "smart_checks_original": sum(data[k].calls for k in keys),
        "policies": {arm: summary(items) for arm, items in observations.items()},
    }
    if name in prior:
        audited = []
        for arm, values in prior[name]["policies"].items():
            if arm in observations:
                baseline = summarize(observations[arm])
                require(
                    all(values[k] == v for k, v in baseline.items()),
                    f"Baseline drift {name} {arm}",
                )
                audited.append(arm)
        result["original_score_parity"] = audited
    if name in ("primary", "transfer", "general", "fdb"):
        deltas = {
            arm: contrast(assignment, keys, observations[PRIMARY], observations[arm])
            for arm in COMPARATORS
        }
        result["primary_minus_control"] = deltas
        result["joint_pass"] = {
            arm: d["premature_pp"]["mean"] < 0
            and d["capped_ms"]["mean"] <= 0
            and d["clean_pp"]["mean"] >= 0
            for arm, d in deltas.items()
        }
        result["one_packet_smart_budget"] = {
            arm: summary(
                [evaluate(arm, k, data, refs, predictions, minimum=8) for k in keys]
            )
            for arm in (PRIMARY, "smart_burst_rule", "smart_burst_fit", TUNED)
        }
        if name != "fdb":
            result["postroll"] = {
                arm: summary(
                    [evaluate(arm, k, data, refs, predictions, True) for k in keys]
                )
                for arm in (PRIMARY, *COMPARATORS)
            }
        result["wait_ms_original"] = {
            arm: dict(
                sorted(
                    Counter(
                        str(d * CLOCK // 1000)
                        for k in keys
                        for t, d in zip(
                            data[k].trace.shared, predictions[k][arm], strict=True
                        )
                        if t <= data[k].duration
                    ).items()
                )
            )
            for arm in (PRIMARY, "smart_burst_fit", "free_fusion", TUNED)
        }
    return result


def verify_cost(data, predictions, assignment, models):
    timing = defaultdict(list)
    for key, row in data.items():
        model = models[str(assignment[key][0])]
        require(predict(row, model) == predictions[key], "Changed exported decisions")
        if assignment[key][0] != TRANSFER:
            continue
        for arm in (PRIMARY, "smart_burst_fit", TUNED):
            policy = model[arm]
            for x, at, expected in zip(
                row.features, row.trace.shared, predictions[key][arm], strict=True
            ):
                if at <= row.duration:
                    start = perf_counter_ns()
                    actual = decide(policy, x)
                    elapsed = perf_counter_ns() - start
                    require(expected == actual, "Non-reproducible decision")
                    timing[arm].append(elapsed / 1000)
    return {arm: distribution(values) for arm, values in timing.items()}


def score():
    clips, data, assignment, predictions, models = locked()
    latency = verify_cost(data, predictions, assignment, models)
    with (CACHE / "timing.jsonl").open("a") as log:
        print(
            json.dumps(
                {
                    "lock_sha256": digest(PREDICTIONS),
                    "decision_us_excluding_upstream": latency,
                }
            ),
            file=log,
        )
    print(json.dumps({"decision_us_excluding_upstream": latency}), flush=True)
    refs, _ = references(clips)
    checked(PRIOR_RESULT, SPEC["preserved_results_sha256"])
    prior = committed(PRIOR_RESULT)["datasets"]
    groups = subsets(data, assignment)
    require(
        len(groups["transfer"]) == 1888 and len(groups["fdb"]) == 137,
        "Missing transfer items",
    )
    result = {
        "lock_sha256": digest(PREDICTIONS),
        "prior_results_sha256": digest(PRIOR_RESULT),
        "primary_arm": PRIMARY,
        "packet_replay_checked_rows": len(data),
        "status": "exploratory_public_aggregate_seen_before_design",
        "datasets": {
            name: summaries(name, keys, data, refs, predictions, assignment, prior)
            for name, keys in groups.items()
        },
    }
    write_json(RESULT, result)
    print(
        json.dumps(
            {
                "result": digest(RESULT),
                "primary": result["datasets"]["primary"]["joint_pass"],
            }
        ),
        flush=True,
    )
