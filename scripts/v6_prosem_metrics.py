from dataclasses import dataclass
from itertools import combinations

import numpy as np

from scripts import v6_prosem as ps


C = len(ps.LABELS)
YN = ps.LABELS.index("yn")
WH = ps.LABELS.index("wh")
DESIGN = ps.SPEC["metrics"]


def validate(logits, shape):
    if logits.shape != shape or logits.dtype.kind != "f" or not np.isfinite(logits).all():
        raise ValueError("Expected finite intent scores")


def macro_f1(truth, prediction):
    confusion = np.bincount(C * truth + prediction, minlength=C*C).reshape(C, C)
    return float((2 * confusion.diagonal() / np.maximum(1, confusion.sum(0) + confusion.sum(1))).mean())


@dataclass
class Panel:
    y: np.ndarray
    groups: np.ndarray
    predicates: np.ndarray
    frames: np.ndarray

    def __post_init__(self):
        if (
            self.y.ndim != 1
            or not len(self.y)
            or self.y.dtype.kind not in "iu"
            or self.y.min() < 0
            or self.y.max() >= C
            or any(a.shape != self.y.shape for a in (self.groups, self.predicates, self.frames))
            or self.frames.dtype.kind not in "iu"
            or np.any(self.frames < 4)
            or np.any(self.frames % 4)
        ):
            raise ValueError("Invalid intent table")
        _, self.script = np.unique(self.groups, return_inverse=True)
        self.size = np.bincount(self.script)
        entries = np.split(np.argsort(self.script, kind="stable"), self.size.cumsum()[:-1])
        matches = []
        for ids in entries:
            if (
                not 2 <= len(ids) <= 4
                or len(set(self.y[ids])) != len(ids)
                or len(set(self.predicates[ids])) != 1
            ):
                raise ValueError("Same-text comparisons need distinct acts and one predicate")
            matches.extend(combinations(ids, 2))
        self.i, self.j = np.array(matches).T
        self.a = self.y[self.i]
        self.b = self.y[self.j]
        self.wh_yn = ((self.a == YN) & (self.b == WH)) | ((self.a == WH) & (self.b == YN))
        lengths = self.frames.astype(np.int64)
        self.close = np.abs(lengths[self.i] - lengths[self.j]) <= 4

    @classmethod
    def merge(cls, panels):
        return cls(
            np.concatenate([p.y for p in panels]),
            np.concatenate([np.char.add(f"{k}-", p.groups.astype(str)) for k, p in enumerate(panels)]),
            np.concatenate([p.predicates for p in panels]),
            np.concatenate([p.frames for p in panels]),
        )

    def order(self, logits):
        validate(logits, (len(self.y), C))
        first = logits[self.i, self.a].astype(float) - logits[self.i, self.b]
        second = logits[self.j, self.a].astype(float) - logits[self.j, self.b]
        return (1 + np.sign(first - second)) * 0.5

    def scores(self, logits):
        ordered = self.order(logits)
        guess = logits.argmax(1)
        correct = guess == self.y
        return {
            "correct": correct,
            "both": correct[self.i] & correct[self.j],
            "exchange": (guess[self.i] == self.b) & (guess[self.j] == self.a),
            "ordered": ordered,
            "conditional": (logits[self.i, self.a] > logits[self.i, self.b])
            & (logits[self.j, self.b] > logits[self.j, self.a]),
        }


def subset(mask, scores):
    if not mask.any():
        return {"n": 0}
    return {
        "n": int(mask.sum()),
        "both": int(scores["both"][mask].sum()),
        "exchange": int(scores["exchange"][mask].sum()),
        "ordered": float(scores["ordered"][mask].mean()),
        "conditional": float(scores["conditional"][mask].mean()),
    }


def summarize(panel, logits):
    scores = panel.scores(logits)
    pred = logits.argmax(1)
    pair_script = panel.script[panel.i]
    solved = np.bincount(panel.script, weights=scores["correct"]) == panel.size
    phrase_order = np.bincount(pair_script, weights=scores["ordered"]) / np.bincount(pair_script)
    return {
        "utterances": len(panel.y),
        "hits": int(scores["correct"].sum()),
        "share_utterances": float(scores["correct"].mean()),
        "macro_f1": macro_f1(panel.y, pred),
        "confusion": np.bincount(C * panel.y + pred, minlength=C*C).reshape(C, C).tolist(),
        "phrases": len(panel.size),
        "all_readings": int(solved.sum()),
        "order_equal_script": float(phrase_order.mean()),
        "pairs": len(panel.i),
        "both": int(scores["both"].sum()),
        "share_pairs": float(scores["both"].mean()),
        "exchange": int(scores["exchange"].sum()),
        "ordered": float(scores["ordered"].mean()),
        "conditional": float(scores["conditional"].mean()),
        "wh_yn": subset(panel.wh_yn, scores),
        "within_tick": subset(panel.close, scores),
        "wh_yn_within_tick": subset(panel.close & panel.wh_yn, scores),
    }


def response(panel, choices):
    validate(choices, (len(panel.y), 2, 2))
    margin = choices[:, :, 0].astype(float) - choices[:, :, 1]
    margin[:, 1] *= -1
    detail = np.where(panel.a == WH, panel.i, panel.j)[panel.wh_yn]
    binary = np.where(panel.a == YN, panel.i, panel.j)[panel.wh_yn]
    if not len(detail):
        return {"pairs": 0}
    true = (margin[detail] > 0) & (margin[binary] < 0)
    reverse = (margin[detail] < 0) & (margin[binary] > 0)
    delta = margin[detail] - margin[binary]
    return {
        "pairs": len(detail),
        "both_correct_each": true.sum(0).tolist(),
        "both_orders_correct": int(true.all(1).sum()),
        "both_orders_swapped": int(reverse.all(1).sum()),
        "mean_margin_both": int(((margin[detail].mean(1) > 0) & (margin[binary].mean(1) < 0)).sum()),
        "ordered": float((0.5 + 0.5 * np.sign(delta.mean(1))).mean()),
    }


def clustered_difference(candidate, control, groups, replicates):
    gain = candidate.astype(float) - control
    _, bins = np.unique(groups, return_inverse=True)
    counts = np.bincount(bins)
    net = np.bincount(bins, weights=gain)
    k = len(net)
    rng = np.random.default_rng(DESIGN["seed"])
    take = rng.integers(k, size=(replicates, k))
    sample = net[take].sum(1) / counts[take].sum(1)
    return {
        "n": len(gain),
        "wins": int((gain > 0).sum()),
        "losses": int((gain < 0).sum()),
        "clusters": k,
        "better": int((net > 0).sum()),
        "worse": int((net < 0).sum()),
        "difference": float(gain.mean()),
        "ci95": np.quantile(sample, [0.025, 0.975]).tolist(),
    }


def compare(panel, logits, control, replicates=DESIGN["replicates"]):
    true = panel.scores(logits)
    if control is None:
        other = {"both": true["exchange"], "ordered": 1 - true["ordered"]}
    else:
        other = panel.scores(control)
    preds = panel.predicates[panel.i]
    result = {}
    for key in ("both", "ordered"):
        result[key] = clustered_difference(true[key], other[key], preds, replicates)
    for label, mask in (("wh_yn", panel.wh_yn), ("within_tick", panel.close)):
        if mask.any():
            result[label] = clustered_difference(true["both"][mask], other["both"][mask], preds[mask], replicates)
    if control is not None:
        result["utterance"] = clustered_difference(true["correct"], other["correct"], panel.predicates, replicates)
    return result
