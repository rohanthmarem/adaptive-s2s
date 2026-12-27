from __future__ import annotations

import math
from collections import defaultdict

from scripts.synthesis_fourier import score as frozen
from scripts.synthesis_margin import metrics
from scripts.synthesis_margin import score as parent
from scripts.synthesis_margin.cases import STRATA
from scripts.synthesis_margin.plan import DRAWS, SEED

from .study import ARMS, RULES


def tails(pairs, draws=DRAWS):
    import numpy as np

    by_group = defaultdict(list)
    for group, before, after in pairs:
        by_group[group].append((before, after, after - before))
    if not by_group or len({len(v) for v in by_group.values()}) != 1:
        raise ValueError("Each sampled trio must include every paired observation")
    data = np.asarray([by_group[g] for g in sorted(by_group)], dtype=np.float64)
    if not np.isfinite(data).all() or np.any(data[:, :, :2] <= 0):
        raise ValueError("Invalid timing observations")
    rank = math.ceil(0.95 * len(pairs)) - 1

    def summarize(sample):
        quantiles = np.partition(sample, rank, axis=-1)[..., rank]
        before, after, delta = quantiles.T
        return np.column_stack((after / before, after - before, delta, sample[:, 2].mean(axis=1)))

    grouped = np.ascontiguousarray(data.transpose(2, 0, 1))
    point = summarize(grouped.reshape(1, 3, -1))[0]
    indices = np.random.default_rng(SEED).integers(0, len(by_group), size=(draws, len(by_group)))
    boot = []
    for start in range(0, draws, 256):
        select = indices[start:start + 256]
        block = grouped[:, select, :].transpose(1, 0, 2, 3).reshape(len(select), 3, -1)
        boot.append(summarize(block))
    intervals = np.quantile(np.concatenate(boot), [0.025, 0.975], axis=0).T
    result = dict(slower=int((grouped[2] > 0).sum()), tied=int((grouped[2] == 0).sum()),
                  max_delta_ms=float(grouped[2].max()))
    for i, key in enumerate(("p95_ratio", "p95_difference_ms", "paired_delta_p95_ms", "mean_delta_ms")):
        result[key] = float(point[i])
        result[key + "_95"] = intervals[i].round(6).tolist()
    return result


def pairs(rows, reference, metric):
    return [(row["group"], row["metrics"][reference]["timing"][metric], row["metrics"]["candidate"]["timing"][metric])
            for row in rows]


def breakdown(rows, reference, metric):
    subsets = defaultdict(list)
    for row, (_, before, after) in zip(rows, pairs(rows, reference, metric), strict=True):
        order = "reference_first" if row["arms"].index(reference) < row["arms"].index("candidate") else "trial_first"
        for label in (order, STRATA[row["position"]]):
            subsets[label].append((before, after))
    result = {}
    for name, values in subsets.items():
        left, right = zip(*values, strict=True)
        result[name] = dict(pairs=len(values), ratio=sum(right) / sum(left),
                            p95_ratio=metrics.p95(right) / metrics.p95(left))
    return result


def compare(warm, cold, reference):
    output = parent.paired(warm, cold, reference, "candidate")
    for key, record in output["timings"].items():
        subset = warm if key in parent.WARM else cold
        record.update(tails(pairs(subset, reference, key)))
        record["subsets"] = breakdown(subset, reference, key)
    return output


def tail_failures(results):
    rule = RULES["decision"]["tail"]
    return [f"{arm}.{key}.p95" for arm in rule["controls"] for key in rule["metrics"]
            if results[arm]["timings"][key]["p95_ratio"] > rule["maximum_p95_ratio"]]


def regressions(results):
    flagged = {}
    for arm, comparison in results.items():
        for key, trial in comparison["timings"].items():
            for label, unit in (("all", trial), *trial["subsets"].items()):
                for name in ("ratio", "p95_ratio"):
                    if unit[name] > 1:
                        flagged[f"{arm}.{key}.{label}.{name}"] = unit[name]
    return flagged


def report(warm, cold):
    results = {arm: compare(warm, cold, arm) for arm in ARMS[:-1]}
    return dict(candidate=results, mean_failures=frozen.time_failures(results),
                tail_failures=tail_failures(results), regressions=regressions(results),
                fused_vs_accelerate=parent.paired(warm, cold, "accelerate", "fused"),
                whole_vs_accelerate=parent.paired(warm, cold, "accelerate", "whole"))
