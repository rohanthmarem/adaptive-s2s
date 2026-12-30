from collections import defaultdict
from itertools import combinations

import numpy as np


def vector(values, count):
    data = np.asarray(values)
    if (
        np.ma.isMaskedArray(values) or data.shape != (count,) or count == 0
        or data.dtype.kind not in "iuf" or not np.isfinite(data).all()
    ):
        raise ValueError("Expected a finite complete P75 vector")
    return data.astype(np.float64, copy=False)


def ranks(values):
    _, indices, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[indices]


def spearman(target, scores):
    x, y = ranks(target), ranks(scores)
    x -= x.mean()
    y -= y.mean()
    norm = np.sqrt((x @ x) * (y @ y))
    return float(np.clip(x @ y / norm, -1, 1)) if norm else None


def uar(target, predictions):
    if (
        np.ma.isMaskedArray(predictions) or predictions.dtype != np.bool_
        or predictions.shape != target.shape
    ):
        raise ValueError("Expected a P75 boolean decision for every clip")
    positive = target > 0
    if not positive.any() or positive.all():
        return None
    return float(50 * (predictions[positive].mean() + (~predictions[~positive]).mean()))


def table(target, scores, decisions):
    truth = vector(target, len(target))
    estimate = vector(scores, len(truth))
    rmse = float(np.sqrt(np.mean((estimate - truth) ** 2)))
    return {
        "rmse": rmse,
        "nrmse_pct": 100 * rmse / 3.23,
        "spearman": spearman(truth, estimate),
        "uar_pct": uar(truth, decisions),
    }


def mean(values):
    return float(np.mean(values)) if len(values) else None


def interval(values):
    if not len(values):
        return None
    rng = np.random.default_rng(7501)
    ids = rng.integers(0, len(values), size=(10000, len(values)))
    samples = np.asarray(values)[ids].mean(axis=1)
    return np.quantile(samples, [0.025, 0.975], method="linear").tolist()


def comparisons(rows, truth):
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row["speaker"], row["sentence"]].append(index)
    pairs = []
    for key, ids in sorted(groups.items()):
        for left, right in combinations(ids, 2):
            styles = tuple(sorted((rows[left]["style"], rows[right]["style"])))
            pairs.append((key, styles, left, right, np.sign(truth[left] - truth[right])))
    return pairs


def concordance(pairs, scores):
    by_group = defaultdict(lambda: defaultdict(list))
    ties = correct = wrong = 0
    for group, style_pair, left, right, direction in pairs:
        if direction == 0:
            continue
        margin = direction * (scores[left] - scores[right])
        correct += int(margin > 0)
        wrong += int(margin < 0)
        ties += int(margin == 0)
        by_group[group][style_pair].append(1.0 if margin > 0 else (0.5 if margin == 0 else 0.0))
    by_speaker = defaultdict(list)
    for (speaker, _), styles in by_group.items():
        by_speaker[speaker].append(mean([mean(takes) for takes in styles.values()]))
    speaker_means = {speaker: mean(values) for speaker, values in sorted(by_speaker.items())}
    n = correct + wrong + ties
    return {
        "pairs": len(pairs),
        "gold_ties": len(pairs) - n,
        "directional": n,
        "correct": correct,
        "incorrect": wrong,
        "score_ties": ties,
        "micro": (correct + 0.5 * ties) / n if n else None,
        "style_strata": len({(group, pair) for group, pair, *_ in pairs}),
        "supported_style_strata": sum(len(styles) for styles in by_group.values()),
        "supported_scripts_by_speaker": len(by_group),
        "supported_speakers": len(by_speaker),
        "speaker_mean": mean(list(speaker_means.values())),
    }, speaker_means


def paired(rows, target, predictions):
    truth = vector(target, len(rows))
    if not {"gated", "prosody"} <= predictions.keys():
        raise ValueError("Missing P75 primary arms")
    all_pairs = comparisons(rows, truth)
    cross = [p for p in all_pairs if p[1][0] != p[1][1]]
    within = [p for p in all_pairs if p[1][0] == p[1][1]]
    styles = sorted({row["style"] for row in rows})
    slices = {"within_style": within, "all": all_pairs}
    for pair in combinations(styles, 2):
        slices["_".join(pair)] = [p for p in cross if p[1] == pair]
    methods = {}
    means = {}
    for name, raw in predictions.items():
        scores = vector(raw, len(rows))
        primary, people = concordance(cross, scores)
        means[name] = people
        methods[name] = {
            "cross_style": primary,
            "speaker_ci95": interval(list(people.values())),
            "sensitivity": {key: concordance(items, scores)[0] for key, items in slices.items()},
        }
    primary = means["gated"]
    comparisons_to_gated = {}
    for other, estimates in means.items():
        if primary.keys() != estimates.keys():
            raise ValueError("Mismatched P75 speaker support")
        if other == "gated":
            continue
        delta = [primary[key] - estimates[key] for key in primary]
        comparisons_to_gated[other] = {
            "mean": mean(delta),
            "speaker_ci95": interval(delta),
            "wins": sum(d > 0 for d in delta),
            "ties": sum(d == 0 for d in delta),
            "losses": sum(d < 0 for d in delta),
        }
    return {
        "records": len(rows),
        "speakers": len({row["speaker"] for row in rows}),
        "speaker_scripts": len({(r["speaker"], r["sentence"]) for r in rows}),
        "methods": methods,
        "gated_minus": comparisons_to_gated,
    }
