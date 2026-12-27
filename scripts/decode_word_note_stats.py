from __future__ import annotations

from collections import Counter
from functools import cache
from itertools import product

import numpy as np
from decode_word_note_panel import ARMS, SEED, SPEC

BASE, PRIMARY, SECONDARY = ARMS


def ratio(n, d):
    return float(n / d) if d else None


def totals(records):
    result = Counter()
    for record in records:
        result.update(record)
    return dict(result)


def pair_counts(records):
    return {
        "edits": sum(r["pairs"]["edits"] for r in records),
        **{k: totals(r["pairs"][k] for r in records) for k in ("reference", "observed")},
    }


@cache
def draws(n):
    if not 1 <= n <= 7:
        raise ValueError("Expected one to seven clusters")
    indices = np.random.default_rng(SEED).integers(n, size=(SPEC["statistics"]["bootstrap_draws"], n))
    signs = np.array(list(product((-1, 1), repeat=n)), float)
    return indices, signs


def contrast(groups, numerators, denominators=None):
    if not groups:
        return None
    ids = np.unique(groups, return_inverse=True)[1]
    if denominators is None:
        denominators = [1] * len(groups)
    nums, dens = np.asarray(numerators, float), np.asarray(denominators, float)
    if (
        nums.shape != ids.shape
        or dens.shape != ids.shape
        or not np.isfinite(nums).all()
        or not np.isfinite(dens).all()
        or (dens < 0).any()
        or np.any((dens == 0) & (nums != 0))
    ):
        raise ValueError("Incomplete paired observations")
    sums = np.bincount(ids, weights=nums)
    counts = np.bincount(ids, weights=dens)
    if not counts.sum():
        return None
    boot, signs = draws(len(sums))
    d = counts[boot].sum(axis=1)
    active = d > 0
    deltas = sums[boot].sum(axis=1)[active] / d[active]
    measured = abs(sums.sum())
    p = float(np.mean(np.abs(signs @ sums) >= measured - 1e-12))
    return {
        "delta": float(sums.sum() / counts.sum()),
        "support": float(counts.sum()),
        "clusters": int((counts > 0).sum()),
        "positive_clusters": int((sums > 0).sum()),
        "valid_draws": len(deltas),
        "ci95": np.quantile(deltas, [0.025, 0.975]).tolist() if (counts > 0).sum() > 1 else None,
        "p_two_sided": p,
    }


def adjust_holm(results):
    ranked = sorted(results, key=lambda k: results[k]["p_two_sided"])
    value = 0.0
    for i, k in enumerate(ranked):
        value = max(value, min(1.0, (len(ranked) - i) * results[k]["p_two_sided"]))
        results[k]["p_holm"] = value


def placement(rows):
    n = sum(r["reference"] for r in rows)
    m = sum(r["observed"] for r in rows)
    result = {"clips": len(rows), "reference": n, "observed": m, "pairs": pair_counts(rows), "arms": {}}
    for name in ARMS:
        err = np.concatenate([r["errors"][name] for r in rows])
        present = np.concatenate([r["valid"][name] for r in rows])
        hit = int(((err <= SPEC["ami"]["collar_ms"] + 1e-8).all(1) & present).sum())
        penalty = sum((r["reference"] - int(r["valid"][name].sum())) * r["duration"] * 1000 for r in rows)
        result["arms"][name] = {
            "correct": hit,
            "both_within": ratio(hit, n),
            "recognized_precision": ratio(hit, m),
            "invalid_matched": int((~present).sum()),
            "matched_mae_ms": float(err.mean()) if err.size else None,
            "matched_median_ms": float(np.median(err)) if err.size else None,
            "matched_p90_ms": float(np.percentile(err, 90)) if err.size else None,
            "all_penalized_mae_ms": float((err[present].sum() / 2 + penalty) / n),
        }
    return result


def ami(rows):
    groups = sorted({r["team"] for r in rows})
    teams = {key: placement([r for r in rows if r["team"] == key]) for key in groups}
    delta = {}
    for name in (PRIMARY, SECONDARY):
        delta[name] = contrast(
            groups,
            [t["arms"][name]["correct"] - t["arms"][BASE]["correct"] for t in teams.values()],
            [t["reference"] for t in teams.values()],
        )
    return {"pooled": placement(rows), "teams": teams, "paired_vs_whisper": delta}


def ap(rows, key):
    kept = []
    excluded = []
    for row in rows:
        scores = [x for arm in ARMS for x in row["arms"][arm]["ranking"][key]["ap"].values()]
        if all(v is None for v in scores):
            excluded.append(row["id"])
        elif any(v is None or not 0 <= v <= 1 for v in scores):
            raise ValueError("All ranking arms require identical word support")
        else:
            kept.append(row)
    if not kept:
        return {"n": 0, "excluded": excluded}
    groups = [r["id"][0] for r in kept]
    scores = {}
    for arm in ARMS:
        records = [r["arms"][arm]["ranking"][key]["ap"] for r in kept]
        scores[arm] = {name: np.array([r[name] for r in records]) for name in records[0]}
    baseline = scores[BASE]
    models = {}
    for name, values in scores.items():
        acoustic = values["acoustic"]
        models[name] = {
            "macro": {k: float(v.mean()) for k, v in values.items()},
            "acoustic_vs_controls": {
                k: contrast(groups, acoustic - v) for k, v in values.items() if k != "acoustic"
            },
        }
        if name != BASE:
            delta = acoustic - baseline["acoustic"]
            control = values["timing"] - baseline["timing"]
            models[name]["vs_whisper"] = {
                "acoustic": contrast(groups, delta),
                "timing": contrast(groups, control),
                "acoustic_minus_timing": contrast(groups, delta - control),
            }
    if key == "center":
        candidate = models[PRIMARY]
        adjust_holm(
            {
                "placement": candidate["vs_whisper"]["acoustic"],
                "timing": candidate["acoustic_vs_controls"]["timing"],
                "interaction": candidate["vs_whisper"]["acoustic_minus_timing"],
            }
        )
    return {"n": len(kept), "excluded": excluded, "models": models}


def conditioned(rows, key):
    groups = [r["id"][0] for r in rows]
    result = {}
    for name in ARMS:
        items = [r["arms"][name]["ranking"][key]["matched_duration"] for r in rows]
        counts = [r["timing"]["pairs"] for r in items]
        if any(c != row["acoustic"]["pairs"] for c, row in zip(counts, items, strict=True)):
            raise ValueError("Unpaired duration sensitivity")
        credit = {
            k: np.array([x[k]["wins"] + 0.5 * x[k]["ties"] for x in items]) for k in ("acoustic", "timing")
        }
        result[name] = {
            "pairs": sum(counts),
            "recordings": sum(n > 0 for n in counts),
            **{k: ratio(v.sum(), sum(counts)) for k, v in credit.items()},
            "paired": contrast(groups, credit["acoustic"] - credit["timing"], counts),
        }
    return result


def delivery(rows, profile):
    groups = [r["id"][0] for r in rows]
    marks = [r["ledger"]["marks"] for r in rows]
    annotated = sum(r["annotated_s"] for r in rows)
    systems = {}
    for arm in ARMS:
        records = [r["arms"][arm]["profiles"][profile] for r in rows]
        controls = {}
        for key in records[0]:
            total = totals(row[key] for row in records)
            n = total["calls"]
            controls[key] = total | {
                "hit_rate": ratio(total["hits"], n),
                "fixed_hit_rate": ratio(total["center_hits"], n),
                "mark_recall": ratio(total["marks"], sum(marks)),
                "fixed_mark_recall": ratio(total["center_marks"], sum(marks)),
                "annotation_fraction": ratio(total["annotated_seconds"], annotated),
            }
        if any(x["acoustic"]["calls"] != x["timing_same_phrase"]["calls"] for x in records):
            raise ValueError("Unequal matched call sets")
        comparisons = {}
        for metric in ("hits", "center_hits", "marks", "center_marks"):
            numerators = [x["acoustic"][metric] - x["timing_same_phrase"][metric] for x in records]
            denominator = marks if metric.endswith("marks") else [x["acoustic"]["calls"] for x in records]
            comparisons[metric] = contrast(groups, numerators, denominator)
        systems[arm] = {"calls": controls, "acoustic_vs_same_phrase_timing": comparisons}
        if arm != BASE:
            previous = [r["arms"][BASE]["profiles"][profile]["acoustic"] for r in rows]
            systems[arm]["recall_vs_whisper"] = {
                metric: contrast(
                    groups,
                    [x["acoustic"][metric] - b[metric] for x, b in zip(records, previous, strict=True)],
                    marks,
                )
                for metric in ("marks", "center_marks")
            }
    return systems


def ivie(rows):
    ledgers = [r["ledger"] for r in rows]
    counts = {
        k: sum(x[k] for x in ledgers)
        for k in ("clock_words", "whisper_words", "marks", "scored", "matched_outside")
    }
    counts.update(
        pairs=pair_counts(ledgers),
        positives=totals(x["positives"] for x in ledgers),
        assignment={key: totals(x["assignment"][key] for x in ledgers) for key in ("center", "span")},
    )
    if any(sum(t.values()) != counts["marks"] for t in counts["assignment"].values()):
        raise ValueError("Missing P marks")
    return {
        "totals": counts,
        "ap": {key: ap(rows, key) for key in ("center", "span")},
        "equal_duration": {key: conditioned(rows, key) for key in ("center", "span")},
        "delivery": {name: delivery(rows, name) for name in SPEC["ivie"]["thresholds"]},
    }
