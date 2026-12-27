import json
from pathlib import Path

import numpy as np

DESIGN = Path("experiments/encoder_v6/zed_protocol.json")
SPEC = json.loads(DESIGN.read_bytes())
WORK = Path("out/encoder_v6/zed")
LABELS = SPEC["test"]["labels"]
HOP = SPEC["clock_ms"] / 1000.0


def reference(duration, emotion, start, end):
    if (
        not 0 <= start < end <= duration
        or not np.isfinite(duration)
        or emotion not in LABELS[1:]
    ):
        raise ValueError("Invalid transition")
    n = int(np.ceil(duration / HOP - 1.0e-10))
    boundaries = np.minimum(np.arange(n + 1) * HOP, duration)
    event = np.diff(np.clip(boundaries, start, end))
    y = np.zeros((n, len(LABELS)))
    y[:, LABELS.index(emotion)] = event
    y[:, 0] = np.maximum(0, np.diff(boundaries) - event)
    return y


def event_ap(event, lengths, scores):
    if event.sum() < 1.0e-12 or (lengths - event).sum() < 1.0e-12:
        return None
    order = np.argsort(-scores, kind="stable")
    ends = np.flatnonzero(np.r_[np.diff(scores[order]) != 0, True])
    hits = np.cumsum(event[order])[ends]
    total = np.cumsum(lengths[order])[ends]
    return float((np.diff(np.r_[0.0, hits]) @ (hits / total)) / hits[-1])


def observation(ref, probs):
    if (
        ref.ndim != 2
        or ref.shape != probs.shape
        or ref.shape[1] != len(LABELS)
        or len(ref) < 1
        or not np.isfinite(ref).all()
        or not np.isfinite(probs).all()
        or (ref < 0).any()
        or (probs < 0).any()
        or not np.allclose(probs.sum(1), 1, atol=1e-6)
        or (ref.sum(1) <= 0).any()
    ):
        raise ValueError("Expected aligned interval lengths and class probabilities")
    decision = probs.argmax(1)
    matrix = ref.T @ np.eye(len(LABELS))[decision]
    late = ref[np.arange(len(ref)), np.r_[0, decision[:-1]]].sum()
    event = ref[:, 1:].sum(1)
    quiet = ref[:, 0].sum()
    hits = np.trace(matrix[1:, 1:])
    return {
        "EDER": float(1.0 - np.trace(matrix) / ref.sum()),
        "late": float(1.0 - late / ref.sum()),
        "hit": float(hits / event.sum()) if event.sum() > 1.0e-12 else None,
        "quiet": float(matrix[0, 0] / quiet) if quiet > 1.0e-12 else None,
        "confusion": matrix.tolist(),
        "event_AP": event_ap(event, ref.sum(1), 1.0 - probs[:, 0]),
    }


def paired(current, control, speakers):
    a, b, groups = map(np.asarray, (current, control, speakers))
    if (
        a.ndim != 1
        or a.shape != b.shape
        or groups.shape != a.shape
        or not len(groups)
        or not np.isfinite(a - b).all()
    ):
        raise ValueError("Unmatched observations")
    _, index = np.unique(groups, return_inverse=True)
    size = np.bincount(index)
    values = np.bincount(index, weights=a - b)
    conf = SPEC["inference"]
    n = len(size)
    weights = np.random.default_rng(conf["seed"]).multinomial(
        n, np.full(n, 1.0 / n), size=conf["draws"]
    )
    deltas = (weights @ values) / (weights @ size)
    return {
        "mean": float(np.mean(a - b)),
        "speaker_macro": float(np.mean(values / size)),
        "ci95": np.quantile(deltas, [0.025, 0.975]).tolist(),
        "speakers": n,
        "n": len(index),
    }


def aggregate(rows):
    if not rows:
        raise ValueError("Empty test set")
    total = np.sum([r["confusion"] for r in rows], axis=0)
    overall = total.sum(1)
    if not (overall > 0).all():
        raise ValueError("An emotion class is missing")
    recall = total.diagonal() / overall
    report = {
        "seconds": float(overall.sum()),
        "EDER": float(np.mean([r["EDER"] for r in rows])),
        "late": float(np.mean([r["late"] for r in rows])),
        "accuracy_within_event": float(total.diagonal()[1:].sum() / overall[1:].sum()),
        "accuracy_outside_event": float(recall[0]),
        "macro_recall": float(recall.mean()),
        "per_label_recall": dict(zip(LABELS, recall.tolist(), strict=True)),
        "confusion_seconds": total.tolist(),
        "tick_classifier_coverage": float(total[:, 1:].sum() / overall.sum()),
    }
    for key in ("hit", "quiet", "event_AP"):
        kept = [r[key] for r in rows if r[key] is not None]
        report[key] = {"mean": float(np.mean(kept)) if kept else None, "n": len(kept)}
    return report
