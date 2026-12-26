import argparse
import gc
import math
import time
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import action_transfer_draft as draft
import numpy as np
from action_transfer_icsi import digest
from action_transfer_stage import (
    CACHE,
    PLAN,
    atomic,
    audio_path,
    fold,
    identifier,
    read_manifest,
)

SPEC = draft.SPEC
LIMIT = SPEC["training"]["max_false_rate"]
HORIZON = SPEC["action"]["horizon_ms"]
SEED = SPEC["signal"]["seed"]
HEADS = CACHE / "heads"


def ratio(n, d):
    return float(n / d) if d > 0 else None


def groups(values):
    return [np.flatnonzero(values == x) for x in np.unique(values)]


def auc(safe, scores):
    good = scores[safe]
    bad = np.sort(scores[~safe])
    return ratio(wins(good, bad), len(good) * len(bad))


def wins(good, sorted_bad):
    low = np.searchsorted(sorted_bad, good, side="left")
    high = np.searchsorted(sorted_bad, good, side="right")
    return 0.5 * (low + high).sum()


def threshold(safe, scores, cap=LIMIT):
    if (
        not 0 <= cap <= 1
        or not safe.any()
        or safe.all()
        or not np.isfinite(scores).all()
        or safe.shape != scores.shape
    ):
        raise ValueError("Invalid threshold set")
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    ties = np.r_[np.diff(sorted_scores) != 0, True]
    correct = np.cumsum(safe[order])
    wrong = np.cumsum(~safe[order])
    feasible = ties & (wrong <= cap * np.count_nonzero(~safe)) & (correct > 0)
    if not feasible.any():
        return None
    best = correct[feasible].max()
    return float(sorted_scores[np.flatnonzero(feasible & (correct == best))[0]])


def launch(scores, cut):
    return np.zeros(len(scores), dtype=bool) if cut is None else scores >= cut


def share(start, subset):
    return {
        "starts": int(start[subset].sum()),
        "decisions": int(subset.sum()),
        "rate": ratio(start[subset].sum(), subset.sum()),
    }


def metrics(safe, act, reentry, scores, start):
    positives = int(safe.sum())
    true_count = int(start[safe].sum())
    false_count = int(start[~safe].sum())
    act_counts = {str(a): share(start, act == a) for a in np.unique(act)}
    complete = act == "complete"
    task = np.isin(act, ["complete", "incomplete"])
    return {
        "auc": auc(safe, scores),
        "manual_complete_vs_incomplete_auc": auc(complete[task], scores[task]),
        "manual_complete_no_return_vs_return_auc": auc(~reentry[complete], scores[complete]),
        "launch": int(start.sum()),
        "false": false_count,
        "true": true_count,
        "fpr": ratio(false_count, np.count_nonzero(~safe)),
        "coverage": ratio(true_count, positives),
        "unsafe_fraction_launched": ratio(false_count, start.sum()),
        "resumptions": share(start, reentry),
        "resumption_fraction_launched": ratio(np.count_nonzero(start & reentry), start.sum()),
        "hypothetical_lead_per_safe_ms": ratio(HORIZON * true_count, positives),
        "manual": act_counts,
        "manual_complete_with_resumption": share(start, reentry & complete),
    }


def paired_draws(safe, source, n=SPEC["metrics"]["bootstrap"]):
    subsets = groups(source)
    k = len(subsets)
    if not k or not n:
        raise ValueError("Empty bootstrap")
    weights = np.random.default_rng(SEED).multinomial(k, np.full(k, 1 / k), size=n).astype(np.float64)
    good = weights @ np.array([safe[idx].sum() for idx in subsets])
    bad = weights @ np.array([(~safe[idx]).sum() for idx in subsets])
    valid = (good > 0) & (bad > 0)
    if not valid.any():
        raise ValueError("No resample contains both classes")
    return subsets, weights[valid], good[valid], bad[valid]


def resample(safe, scores, start, draws):
    subsets, weights, good, bad = draws
    yes = [scores[i][safe[i]] for i in subsets]
    no = [np.sort(scores[i][~safe[i]]) for i in subsets]
    matrix = np.array([[wins(x, y) for y in no] for x in yes])
    correct = np.array([np.sum(start[i] & safe[i]) for i in subsets])
    wrong = np.array([np.sum(start[i] & ~safe[i]) for i in subsets])
    return {
        "auc": np.sum((weights @ matrix) * weights, axis=1) / (good * bad),
        "coverage": (weights @ correct) / good,
        "fpr": (weights @ wrong) / bad,
    }


def interval(sample):
    return np.quantile(sample, [0.025, 0.975]).tolist()


def paired_compare(results, bootstrap, first, second):
    report = {}
    for metric in ("auc", "coverage", "fpr"):
        delta = bootstrap[first][metric] - bootstrap[second][metric]
        report[metric] = {
            "delta": results[first][metric] - results[second][metric],
            "paired_95": interval(delta),
        }
    return report


@dataclass
class Decisions:
    part: str
    rows: list
    selections: list
    clip_ids: list
    clock: np.ndarray
    safe: np.ndarray
    act: np.ndarray
    reentry: np.ndarray
    source: np.ndarray
    report: dict

    def features(self, arm, view):
        if arm == "timing":
            return [self.clock]
        chunks = []
        if arm not in ("raw", *draft.MODELS) or view not in ("ordered", "shuffled"):
            raise ValueError("Unregistered feature arm")
        signatures = []
        for row, idx, keys in zip(self.rows, self.selections, self.clip_ids, strict=True):
            path = draft.cache_path(row, arm)
            front = digest(draft.cache_path(row, "raw")) if arm != "raw" else ""
            expected = draft.stamp(row, arm, front)
            with np.load(path, allow_pickle=False) as f:
                if f["signature"].item() != expected or not np.array_equal(keys, f["ids"]):
                    raise ValueError("Unmatched acoustic decisions")
                matrix = f[view]
                if matrix.ndim != 2 or len(matrix) != len(keys) or not np.isfinite(matrix).all():
                    raise ValueError("Bad feature matrix")
                chunks.append(matrix[idx])
            signatures.append(digest(path))
        self.report["feature_digests"][arm] = identifier(signatures)
        return [self.clock, np.concatenate(chunks)]


def decisions(part):
    if part not in ("train", "dev"):
        raise ValueError("Unreleased split")
    rows = read_manifest()[part]
    exclusions, counts = Counter(), Counter()
    selections, clip_ids, clock, keys, labels, sources, raw_digests, label_digests = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    gates = 0
    for row in rows:
        if fold(row["clip"]) != part:
            raise ValueError("Source leakage")
        raw_path = draft.cache_path(row, "raw")
        with np.load(raw_path, allow_pickle=False) as f:
            ids = f["ids"]
            if (
                f["signature"].item() != draft.stamp(row, "raw")
                or ids.shape != (len(ids), 2)
                or len(np.unique(ids, axis=0)) != len(ids)
            ):
                raise ValueError("Corrupt or duplicate decisions")
            reasons, items = draft.outcomes(row, ids, int(f["samples"]))
            gates += len(ids)
            exclusions.update(reasons)
            idx = np.flatnonzero([case is not None for case in items])
            selections.append(idx)
            clip_ids.append(ids)
            clock.append(f["timing"][idx])
            for i in idx:
                case = items[i]
                keys.append([row["audio"], *ids[i].tolist()])
                labels.append(case)
                sources.append(row["source"])
                counts[case["act"]] += 1
        raw_digests.append(digest(raw_path))
        label_digests.append(digest(audio_path(row).with_suffix(".labels")))
    safe = np.array([x["safe"] for x in labels], bool)
    reentry = np.array([x["return"] for x in labels], bool)
    act = np.array([x["act"] for x in labels])
    inputs = np.concatenate(clock)
    if exclusions.pop("scored", 0) != len(labels) or gates != sum(exclusions.values()) + len(labels):
        raise ValueError("Unreconciled denominator")
    if not 0 < safe.sum() < len(labels) or not np.isfinite(inputs).all() or inputs.shape != (len(labels), 16):
        raise ValueError("Invalid features or single class split")
    report = {
        "clips": len(rows),
        "clips_with_scored": sum(bool(i.size) for i in selections),
        "sources": len({x["source"] for x in rows}),
        "sources_with_scored": len(set(sources)),
        "gates": gates,
        "scored": len(keys),
        "safe": int(safe.sum()),
        "unsafe": int((~safe).sum()),
        "reentry": int(reentry.sum()),
        "manual": counts,
        "excluded": exclusions,
        "decision_digest": identifier(keys),
        "label_digest": identifier(label_digests),
        "feature_digests": {"raw": identifier(raw_digests)},
        "padding_cases": sum(k[2] < draft.WINDOW_MS + draft.SILENCE_MS for k in keys),
        "gap_min_p50_max_ms": np.quantile([x["gap"] for x in labels], [0, 0.5, 1]).tolist(),
    }
    return Decisions(part, rows, selections, clip_ids, inputs, safe, act, reentry, np.array(sources), report)


@dataclass(frozen=True)
class Transform:
    center: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, blocks):
        means = []
        scales = []
        for x in blocks:
            means.append(x.mean(axis=0, dtype=np.float64))
            sd = x.std(axis=0, dtype=np.float64)
            scales.append(np.where(sd > 1e-9, sd, 1.0) * math.sqrt(x.shape[1]))
        return cls(np.concatenate(means), np.concatenate(scales))

    def apply(self, blocks):
        x = np.concatenate(blocks, axis=1, dtype=np.float64)
        if x.shape[1] != len(self.center) or not np.isfinite(x).all():
            raise ValueError("Bad head features")
        x -= self.center
        x /= self.scale
        return x


def fit_head(blocks, safe):
    from sklearn.linear_model import LogisticRegression

    transform = Transform.fit(blocks)
    spec = SPEC["training"]
    model = LogisticRegression(
        C=spec["C"],
        max_iter=spec["max_iterations"],
        class_weight="balanced",
        solver="lbfgs",
        random_state=SEED,
        tol=1e-7,
    )
    model.fit(transform.apply(blocks), safe)
    if not np.array_equal(model.classes_, [False, True]) or model.n_iter_[0] >= spec["max_iterations"]:
        raise ValueError("Unconverged head or wrong orientation")
    return transform, model.coef_[0], float(model.intercept_[0]), int(model.n_iter_[0])


def run(arms):
    from sklearn import __version__ as sklearn_version

    start = time.monotonic()
    train, dev = decisions("train"), decisions("dev")
    if set(train.source) & set(dev.source):
        raise ValueError("Session overlap")
    draws = paired_draws(dev.safe, dev.source)
    tables = {}
    sampling = {}
    heads = {}
    predictions = {}

    def score(name, values, cut):
        if not np.isfinite(values).all() or values.shape != dev.safe.shape:
            raise ValueError("Invalid probe scores")
        actions = launch(values, cut)
        table = metrics(dev.safe, dev.act, dev.reentry, values, actions)
        sample = resample(dev.safe, values, actions, draws)
        table.update(threshold=cut, conditional_95={k: interval(v) for k, v in sample.items()})
        predictions[name] = values
        tables[name] = table
        sampling[name] = sample
        print(name, round(table["auc"], 5), round(table["coverage"], 5), round(table["fpr"], 5), flush=True)

    score("never", np.zeros(len(dev.safe)), None)
    score("always", np.zeros(len(dev.safe)), 0.0)
    for arm in ("timing", *arms):
        for view in ["ordered"] if arm == "timing" else ["ordered", "shuffled"]:
            name = arm if view == "ordered" else arm + "_shuffled"
            before = time.monotonic()
            norm, weight, bias, niter = fit_head(train.features(arm, view), train.safe)

            values = norm.apply(dev.features(arm, view)) @ weight + bias
            cut = threshold(dev.safe, values)
            score(name, values, cut)
            if arm != "timing" and view == "ordered":
                permuted = norm.apply(dev.features(arm, "shuffled")) @ weight + bias
                score(name + "_permuted_eval", permuted, cut)
            location = HEADS / (name + ".npz")
            stamp = identifier(
                {
                    "train": train.report["decision_digest"],
                    "dev": dev.report["decision_digest"],
                    "protocol": digest(PLAN),
                    "source": digest(Path(__file__)),
                    "name": name,
                }
            )
            draft.save(
                location,
                stamp,
                center=norm.center,
                scale=norm.scale,
                weight=weight,
                bias=bias,
                threshold=np.array([]) if cut is None else np.array([cut]),
            )
            heads[name] = {
                "sha256": digest(location),
                "iterations": niter,
                "width": len(weight),
                "elapsed_seconds": round(time.monotonic() - before, 4),
            }
            gc.collect()

    comparisons = [
        tuple(SPEC["training"]["primary_comparison"]),
        ("unit232", "v5"),
        ("raw", "timing"),
        ("v5", "raw"),
    ]
    if "scale232" in arms:
        comparisons.extend([("scale232", "raw"), ("scale232", "unit232")])
    for arm in arms:
        comparisons.extend([(arm, arm + "_shuffled"), (arm, arm + "_permuted_eval")])
    paired = {f"{a}-{b}": paired_compare(tables, sampling, a, b) for a, b in comparisons}
    pred_path = HEADS / "development.npz"
    draft.save(pred_path, dev.report["decision_digest"], **predictions)
    record = {
        "ended_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "duration_s": round(time.monotonic() - start, 3),
        "plan_sha256": digest(PLAN),
        "readout_sha256": digest(Path(__file__)),
        "extractor_sha256": digest(Path(draft.__file__)),
        "sklearn": sklearn_version,
        "numpy": np.__version__,
        "train": train.report,
        "dev": dev.report,
        "heads": heads,
        "threshold_selected_on": "dev",
        "dev_scores_sha256": digest(pred_path),
        "metrics": tables,
        "bootstrap_draws": len(draws[1]),
        "paired": paired,
    }
    atomic(CACHE / "development.json", record)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--without-scale", action="store_true")
    args = parser.parse_args()
    run(["raw", "v5", "unit232"] + ([] if args.without_scale else ["scale232"]))
