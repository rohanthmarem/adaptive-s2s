import numpy as np

from scripts import policy_sina_metrics as metrics
from scripts import policy_sina_readout as reader


SPLITS = ("csif", "sicv1", "sicv2", "sicv3")


def check(held, raw):
    if set(raw) != {"ids", "scores", "decisions", "selection"}:
        raise ValueError("Unexpected P75 prediction fields")
    if raw["ids"] != [r["uid"] for r in held] or set(raw["selection"]) != set(reader.METHODS):
        raise ValueError("Mismatched P75 prediction coverage")
    for choice in raw["selection"].values():
        if set(choice) != {"regression", "classification"} or any(
            type(c) not in (float, int) or c not in reader.GRID for c in choice.values()
        ):
            raise ValueError("Out-of-protocol P75 calibration")
    for key in ("scores", "decisions"):
        if set(raw[key]) != set(reader.ARMS):
            raise ValueError("Incomplete P75 arm set")
    n = len(held)
    scores = {arm: metrics.vector(raw["scores"][arm], n) for arm in reader.ARMS}
    decisions = {arm: np.asarray(raw["decisions"][arm]) for arm in reader.ARMS}
    if any(x.dtype != np.bool_ or x.shape != (n,) for x in decisions.values()):
        raise ValueError("Missing or invalid P75 decisions")
    if np.any(scores["chance"] != 0) or len(np.unique(decisions["chance"])) != 1:
        raise ValueError("P75 constant control changed")
    order = reader.shift(held)
    script = np.array([row["sentence"] for row in held])
    _, first, inverse = np.unique(script, return_index=True, return_inverse=True)
    for values in (scores, decisions):
        if not np.array_equal(values["gated"][order], values["gated_shuffled"]):
            raise ValueError("P75 shift control changed")
        if not np.array_equal(values["text"][first][inverse], values["text"]):
            raise ValueError("P75 script-only predictions differ across deliveries")
    return scores, decisions


def table_for_fold(y, estimates, decisions):
    return {name: metrics.table(y, estimates[name], decisions[name]) for name in reader.ARMS}


def average(tables):
    result = {}
    for arm in reader.ARMS:
        result[arm] = {}
        for metric in tables[0][arm]:
            values = [table[arm][metric] for table in tables]
            result[arm][metric] = None if None in values else metrics.mean(values)
    return result


def population(rows, y, reference):
    counts = {}
    for name in ("CSIF", "SICV"):
        ref = reference[name]
        parts = np.array([row[name.lower()] for row in rows])
        positive = [int(np.sum((parts == part) & (y > 0))) for part in ref["order"]]
        negative = [int(np.sum((parts == part) & (y <= 0))) for part in ref["order"]]
        counts[name] = {
            "positive": positive,
            "negative": negative,
            "matches_table_1": (positive, negative) == (ref["positive"], ref["negative"]),
        }
    return counts


def paired_views(rows, truth, estimates, included):
    whole = metrics.paired(rows, truth, estimates)
    if included.all():
        strict = whole
    else:
        strict = metrics.paired(
            [row for row, keep in zip(rows, included, strict=True) if keep],
            truth[included],
            {arm: scores[included] for arm, scores in estimates.items()},
        )
    all_gated = whole["methods"]["gated"]
    strict_gated = strict["methods"]["gated"]
    return {
        "pairs": whole,
        "strict_pairs": strict,
        "omitted_matched_pairs": {
            "all_styles": all_gated["sensitivity"]["all"]["pairs"] - strict_gated["sensitivity"]["all"]["pairs"],
            "cross_style": all_gated["cross_style"]["pairs"] - strict_gated["cross_style"]["pairs"],
            "directional": all_gated["cross_style"]["directional"] - strict_gated["cross_style"]["directional"],
        },
    }


def report(rows, target, forecasts, reference, ambiguous):
    y = metrics.vector(target, len(rows))
    if type(ambiguous) is not int or not 0 <= ambiguous < len(rows):
        raise ValueError("Expected exactly one P75B script exception")
    included = np.arange(len(rows)) != ambiguous
    if set(forecasts) != set(SPLITS):
        raise ValueError("Require all P75 partitions before scoring")
    result = {"population": population(rows, y, reference)}
    combined_scores = {name: np.empty(len(y)) for name in reader.ARMS}
    combined_classes = {name: np.empty(len(y), bool) for name in reader.ARMS}
    seen = np.zeros(len(y), dtype=int)
    folds = {}
    for name in SPLITS:
        split = reader.split(rows, name)
        held = [rows[i] for i in split.held]
        estimates, decisions = check(held, forecasts[name])
        if decisions["chance"][0] != (2 * np.count_nonzero(y[split.fit] > 0) > len(split.fit)):
            raise ValueError("P75 majority was not fitted on training rows")
        summary = table_for_fold(y[split.held], estimates, decisions)
        if name == "csif":
            result["CSIF"] = {
                "table": summary,
                **paired_views(held, y[split.held], estimates, included[split.held]),
            }
        else:
            seen[split.held] += 1
            folds[name] = {"records": len(held), "table": summary}
            for arm in reader.ARMS:
                combined_scores[arm][split.held] = estimates[arm]
                combined_classes[arm][split.held] = decisions[arm]
    if not np.all(seen == 1):
        raise ValueError("P75 SICV predictions do not cover each record once")
    result["SICV"] = {
        "table": table_for_fold(y, combined_scores, combined_classes),
        "folds": folds,
        "fold_mean": average([f["table"] for f in folds.values()]),
        **paired_views(rows, y, combined_scores, included),
    }
    result["selection"] = {name: forecasts[name]["selection"] for name in SPLITS}
    return result


def reference_deltas(summary, published):
    metrics_order = ("rmse", "nrmse_pct", "spearman", "uar_pct")
    return {
        "columns": published["columns"],
        "unadjusted_difference_gated_minus_published": {
            family: {
                metric: [
                    None if observed[metric] is None else observed[metric] - baseline
                    for baseline in row
                ]
                for metric, row in zip(metrics_order, published[family], strict=True)
            }
            for family, observed in ((key, summary[key]["table"]["gated"]) for key in ("CSIF", "SICV"))
        },
        "exact_replication": False,
    }
