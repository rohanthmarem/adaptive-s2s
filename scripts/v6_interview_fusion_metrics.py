from __future__ import annotations

import hashlib

import numpy as np

from scripts.v6_interview_fusion_data import CFG, LABELS, groups, require
from scripts.v6_interview_fusion_model import pair_rows, product

EVAL = CFG["evaluation"]
MAIN = "fusion-text"
GAP = "words_score_gap_at_most_025"
CONTRASTS = [
    MAIN,
    "fusion-words",
    "fusion-text_flexible",
    "fusion-roll_fit",
    "fusion-matched_fit",
    "fusion-roll_test",
    "fusion-matched_test",
    "fusion-video_test",
    "fusion-valence",
    "fusion-linear",
    "fusion-v5_fusion",
    "fusion-frames",
    "forced-text",
    "bank-text",
    "duration_fusion-duration_text",
    "rank_fusion-rank_text",
    "rank_fusion-rank_roll",
    "rank_fusion-words",
    "selected_plus_words-words",
    "linear-text",
    "valence-text",
    "frames-text",
    "v5_fusion-text",
    "text_flexible-text",
    "duration_text-text",
]


def resample(n, draws):
    sampled = np.random.default_rng(EVAL["seed"]).integers(
        n, size=(draws, n), dtype=np.int32
    )
    sampled += n * np.arange(draws, dtype=np.int32)[:, None]
    return np.bincount(sampled.ravel(), minlength=n * draws).reshape(draws, n)


def interval(draws, n):
    return np.quantile(draws, [0.025, 0.975]).tolist() if n > 1 else None


def contrast(gap, boot):
    return {
        "delta": float(gap.mean()),
        "paired95": interval(boot, len(gap)),
        "wins": int((gap > 0).sum()),
        "ties": int((gap == 0).sum()),
        "losses": int((gap < 0).sum()),
    }


def summarize(names, points, draws, contrasts, *, loss=False):
    n = len(points)
    bank = product(resample(n, draws) / n, points)
    mean = points.mean(axis=0)
    arms = {
        name: {"score": float(mean[i]), "interval95": interval(bank[:, i], n)}
        for i, name in enumerate(names)
    }
    paired = {}
    for tag in contrasts:
        a, b = tag.split("-")
        if a in arms and b in arms:
            i, j = names.index(a), names.index(b)
            paired[tag] = contrast(points[:, i] - points[:, j], bank[:, i] - bank[:, j])
            if loss:
                entry = paired[tag]
                entry["wins"], entry["losses"] = entry["losses"], entry["wins"]
    return {"arms": arms, "comparisons": paired}


def masks(clips, y, i, j):
    delta = y[j] - y[i]
    same = clips.recording[i] == clips.recording[j]
    hard = np.abs(clips.words[j] - clips.words[i]) <= 0.25
    return {
        "all": np.ones(len(i), bool),
        "same_recording": same,
        GAP: hard,
        "same_recording_and_hard": same & hard,
        "adjacent_labels": delta == 1,
        "opposite_labels": delta == 2,
        "negative_vs_neutral": (y[i] == 0) & (y[j] == 1),
        "positive_vs_neutral": (y[i] == 1) & (y[j] == 2),
    }


def parity(reference, report):
    for key, expected in reference["results"].items():
        if key == "equal_ASR_words":
            continue
        entry = report[key]
        require(
            (entry["pairs"], entry["speakers"])
            == (expected["pairs"], expected["speakers"]),
            "Pair set changed",
        )
        for metric in ("arms", "comparisons"):
            for arm, stats in expected[metric].items():
                for name, value in stats.items():
                    require(
                        np.allclose(
                            value, entry[metric][arm][name], rtol=0, atol=1e-12
                        ),
                        f"Parent parity failed: {key} {arm} {name}",
                    )


def ordinal(clips, y, scores, draws, reference=None):
    names = list(scores)
    bank = np.column_stack(list(scores.values()))
    subsets = {key: [] for key in ["all", *EVAL["controls"]]}
    for i, j in pair_rows(clips.speaker, y):
        credit = (1 + np.sign(bank[j] - bank[i])) * 0.5
        for key, mask in masks(clips, y, i, j).items():
            if mask.any():
                subsets[key].append(
                    (int(mask.sum()), credit[mask].mean(axis=0), clips.fold[i[0]])
                )
    report = {}
    for key, rows in subsets.items():
        report[key] = {"pairs": sum(row[0] for row in rows), "speakers": len(rows)}
        if not rows:
            continue
        contrasts = list(CONTRASTS)
        if reference is not None and key in reference["results"]:
            contrasts += list(reference["results"][key]["comparisons"])
        points = np.stack([row[1] for row in rows])
        report[key].update(summarize(names, points, draws, contrasts))
        if key == "all":
            gap = points[:, names.index("fusion")] - points[:, names.index("text")]
            folds = np.array([row[2] for row in rows])
            report[key]["per_outer_fold_delta"] = [
                float(gap[folds == v].mean()) for v in np.unique(folds)
            ]
            report[key]["omit_one_fold_delta"] = [
                float(gap[folds != v].mean()) for v in np.unique(folds)
            ]
            if len(gap) > 1:
                report[key]["posthoc_influence"] = influence(clips, y, rows, gap, folds)
    if reference is not None:
        parity(reference, report)
        retain = set(CFG["controls"]["raw"]) | (
            set(scores) - set(reference["results"]["all"]["arms"])
        )
        for result in report.values():
            if "arms" in result:
                result["arms"] = {
                    k: v for k, v in result["arms"].items() if k in retain
                }
                result["comparisons"] = {
                    k: v for k, v in result["comparisons"].items() if k in CONTRASTS
                }
    return report


def influence(clips, y, rows, gap, folds):
    counts = np.array([row[0] for row in rows])
    omit = (gap.sum() - gap) / (len(gap) - 1)
    return {
        "pair_weighted_delta": float(np.sum(counts * gap) / counts.sum()),
        "min_max_omit_one_speaker_delta": [float(omit.min()), float(omit.max())],
        "folds": [
            {
                "support": np.bincount(y[clips.fold == k], minlength=3).tolist(),
                "pairs": int(counts[folds == k].sum()),
                "speaker_pair_count_min": int(counts[folds == k].min()),
                "delta_min_median_max": np.quantile(
                    gap[folds == k], [0, 0.5, 1]
                ).tolist(),
            }
            for k in np.unique(folds)
        ],
    }


def safe_divide(x, y):
    return np.divide(x, y, out=np.zeros_like(x, dtype=float), where=y != 0)


def performance(matrix):
    truth = matrix.sum(axis=-1)
    predicted = matrix.sum(axis=-2)
    hits = np.diagonal(matrix, axis1=-2, axis2=-1)
    f1 = safe_divide(2 * hits, truth + predicted)
    return {
        "accuracy": hits.sum(axis=-1) / truth.sum(axis=-1),
        "macro_f1": f1.mean(axis=-1),
        "precision": safe_divide(hits, predicted),
        "recall": safe_divide(hits, truth),
        "f1": f1,
    }


def errors(speakers, y, probs, draws):
    speaker_rows = groups(speakers)
    n = len(speaker_rows)
    counts = resample(n, draws)
    classes = {}
    proper = {}
    decisions = {key: p.argmax(axis=1) for key, p in probs.items()}
    bootstrap = {}
    for name, p in probs.items():
        require(
            p.shape == (len(y), 3) and np.allclose(p.sum(axis=1), 1) and (p > 0).all(),
            "Invalid probabilities",
        )
        answer = decisions[name]
        hits = answer == y
        indices = 3 * y + answer
        matrices = np.stack(
            [np.bincount(indices[r], minlength=9) for r in speaker_rows]
        )
        pooled = matrices.sum(axis=0).reshape(3, 3)
        baseline = (
            decisions["duration_text" if name.startswith("duration_") else "text"] == y
        )
        stats = {
            "confusion_true_by_predicted": pooled.tolist(),
            "rescued_by_true_class": np.bincount(
                y[hits & ~baseline], minlength=3
            ).tolist(),
            "harmed_by_true_class": np.bincount(
                y[~hits & baseline], minlength=3
            ).tolist(),
            **{k: v.tolist() for k, v in performance(pooled).items()},
        }
        classes[name] = stats
        if name in {
            "fusion",
            "text",
            "duration_text",
            "duration_fusion",
            "text_flexible",
            "roll_fit",
            "matched_fit",
        }:
            metrics = performance(product(counts, matrices).reshape(-1, 3, 3))
            bootstrap[name] = {
                k: metrics[k] for k in ("accuracy", "macro_f1", "recall")
            }
        actual = p[np.arange(len(y)), y]
        losses = np.column_stack(
            (-np.log(actual), np.sum(p**2, axis=1) + 1 - 2 * actual)
        )
        proper[name] = np.stack([losses[r].mean(axis=0) for r in speaker_rows])
    changes = {}
    for comparison in CONTRASTS:
        left, right = comparison.split("-")
        if left in bootstrap and right in bootstrap:
            changes[comparison] = {}
            for k, first in bootstrap[left].items():
                difference = np.array(classes[left][k]) - np.array(classes[right][k])
                changes[comparison][k] = {
                    "delta": difference.tolist(),
                    "paired95": np.quantile(
                        first - bootstrap[right][k], [0.025, 0.975], axis=0
                    ).tolist(),
                }
    return {
        "order": LABELS,
        "support": np.bincount(y, minlength=3).tolist(),
        "pooled": classes,
        "paired_pooled": changes,
        "speaker_mean_loss": {
            metric: summarize(
                list(proper),
                np.column_stack([a[:, i] for a in proper.values()]),
                draws,
                CONTRASTS,
                loss=True,
            )
            for i, metric in enumerate(["nll", "brier"])
        },
    }


def recount(speaker, y, p):
    scores = p[:, 2] - p[:, 0]
    confusion = np.zeros((3, 3), int)
    for label, prob in zip(y, p, strict=True):
        confusion[label, max(range(3), key=prob.__getitem__)] += 1
    values = []
    for r in groups(speaker):
        count = 0
        credit = 0
        for label in (1, 2):
            low = np.sort(scores[r[y[r] < label]])
            high = scores[r[y[r] == label]]
            count += len(low) * len(high)
            credit += (
                np.searchsorted(low, high, side="left").sum()
                + np.searchsorted(low, high, side="right").sum()
            ) / 2
        if count:
            values.append(credit / count)
    return float(np.mean(values)), confusion.tolist()


def evaluate(clips, y, raw, forecasts, reference=None, draws=EVAL["bootstrap"]):
    require(
        not raw.keys() & forecasts.keys(), "Frozen forecast shadowed by learned arm"
    )
    probs = {k: v for k, v in forecasts.items() if v.ndim == 2}
    scores = raw | {
        k: (v[:, 2] - v[:, 0] if v.ndim == 2 else v) for k, v in forecasts.items()
    }
    ordering = ordinal(clips, y, scores, draws, reference)
    classes = errors(clips.speaker, y, probs, draws)
    result = ordering["all"]
    for key in ("fusion", "text"):
        score, matrix = recount(clips.speaker, y, probs[key])
        require(
            abs(score - result["arms"][key]["score"]) < 1e-12
            and matrix == classes["pooled"][key]["confusion_true_by_predicted"],
            "Independent recount failed",
        )
    contrasts = result["comparisons"]
    checks = [
        contrasts[MAIN]["paired95"][0] > 0,
        contrasts["fusion-roll_fit"]["delta"] > 0,
        contrasts["fusion-matched_fit"]["delta"] > 0,
        contrasts["duration_fusion-duration_text"]["delta"] > 0,
    ]
    return {
        "evidence_checks": dict(zip(EVAL["evidence_bar"][:4], checks, strict=True)),
        "evidence_bar_passed": all(checks),
        "ordinal": ordering,
        "classification": classes,
        "forecast_sha256_rounded_10": {
            k: hashlib.sha256(v.round(10).astype("<f8").tobytes()).hexdigest()
            for k, v in forecasts.items()
        },
    }
