from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from functools import cache
from itertools import product

import numpy as np

from scripts import policy_ami_yeah as study
from scripts import policy_ami_yeah_model as model
from scripts.policy_ami_yeah import floor, require

DRAWS = 20_000
SEED = 20261229031


@cache
def resamples(n):
    require(1 <= n <= 7, "unexpected evaluation team count")
    rng = random.Random(SEED)
    draws = np.fromiter((rng.randrange(n) for _ in range(n * DRAWS)), dtype=np.int8, count=n * DRAWS)
    return draws.reshape(DRAWS, n)


def uncertainty(delta):
    n = len(delta)
    if not n:
        return None
    delta = np.asarray(delta, dtype=float)
    estimates = delta[resamples(n)].mean(1)
    observed = math.fsum(delta)
    extreme = sum(abs(math.fsum(delta * signs)) >= abs(observed)
                  for signs in product((-1, 1), repeat=n))
    return {
        "delta": observed / n,
        "team_bootstrap_95": np.quantile(estimates, [0.025, 0.975], method="linear").tolist(),
        "two_sided_sign_flip": extreme / (2**n),
        "leave_one_team_out": [(observed - float(x)) / (n - 1) for x in delta] if n > 1 else [],
        "per_team": delta.tolist(),
    }


def calibration(y, p):
    if not len(y):
        return None
    truth = np.eye(p.shape[1])[y]
    confidence = p.max(1)
    correct = p.argmax(1) == y
    index = np.searchsorted((0.2, 0.4, 0.6, 0.8), confidence, side="right")
    bins = []
    for i in range(5):
        b = index == i
        bins.append([int(b.sum()), float(confidence[b].mean()) if b.any() else None,
                     float(correct[b].mean()) if b.any() else None])
    return {
        "n": len(y),
        "nll": float(-np.log(np.maximum(1e-12, p[np.arange(len(y)), y])).mean()),
        "brier": float(((p - truth)**2).sum(1).mean()),
        "bins_n_confidence_accuracy": bins,
    }


def classification(y, logits, temperature, supported, denominator, *, reliability):
    classes = logits.shape[1]
    known = (y >= 0) & (y < classes)
    available = supported & known
    pred = logits.argmax(1)
    confusion = np.zeros((classes, classes + 1), np.int64)
    np.add.at(confusion, (y[known], np.where(supported, pred, classes)[known]), 1)
    count = confusion.sum(1)
    tp = confusion.diagonal()
    recall = [int(hit) / int(n) if n else None for hit, n in zip(tp, count, strict=True)]
    total = int(tp.sum())
    stats = {
        "n": len(y), "known": int(known.sum()), "available_known": int(available.sum()),
        "available": int(supported.sum()), "failures_known": int((known & ~supported).sum()),
        "confusion_last_column_failure": confusion.tolist(),
        "recall": recall, "balanced_accuracy": float((tp / count).mean()) if count.all() else None,
        "macro_f1": float((2 * tp / (count + confusion[:, :classes].sum(0))).mean()) if count.all() else None,
        "correct": total, "trigger_n": denominator, "trigger_lower_bound": total / denominator if denominator else None,
    }
    if reliability:
        z = logits[available]
        stats["raw"] = calibration(y[available], model.softmax(z)) if len(z) else None
        stats["calibrated"] = calibration(y[available], model.softmax(z / temperature[available, None])) if len(z) else None
        if (known & ~supported).any():
            stats["calibrated_including_fallback"] = calibration(
                y[known], model.softmax(logits[known] / temperature[known, None])
            )
    return stats


def opaque(name):
    return floor.sha("p31/" + name)[:16]


class Matches:
    def __init__(self, items, allow):
        indices = {item.key: i for i, item in enumerate(items) if allow[i]}
        require(len(indices) == int(allow.sum()), "repeated pairing key")
        pairs = list(study.pairs(items[i].pair_row() for i in indices.values()))
        self.positive = np.asarray([indices[p] for p, _ in pairs], int)
        self.negative = np.asarray([indices[b] for _, b in pairs], int)
        require(len(set(self.positive) | set(self.negative)) == 2 * len(pairs), "pair reuse")
        units = defaultdict(lambda: defaultdict(list))
        for k, (a, b) in enumerate(zip(self.positive, self.negative, strict=True)):
            left, right = items[a], items[b]
            require(left.team == right.team and left.speaker == right.speaker, "crossed pair")
            units[left.team][left.speaker].append(k)
        self.teams = sorted(units)
        self.members = [list(units[t].values()) for t in self.teams]
        self.names = [opaque(t) for t in self.teams]
        eligible = [items[i] for i in indices.values() if items[i].role in study.ROLES[:2]]
        available_teams = {item.team for i, item in enumerate(items) if allow[i]}
        self.support = {
            "pairs": len(pairs), "binary": len(eligible), "unmatched": len(eligible) - 2 * len(pairs),
            "unmatched_by_role": [sum(item.role == r for item in eligible) - len(pairs) for r in study.ROLES[:2]],
            "teams_missing_pairs": sorted(opaque(t) for t in available_teams - set(self.teams)),
            "team_order": self.names, "speakers": sum(map(len, self.members)),
            "per_team_speakers": list(map(len, self.members)),
            "per_team_pairs": [sum(map(len, members)) for members in self.members],
        }

    def reduce(self, values):
        return np.asarray([np.mean([values[ids].mean() for ids in group]) for group in self.members])

    def evaluate(self, logits, ok):
        margin = logits[:, 1] - logits[:, 0]
        positive = margin[self.positive]
        negative = margin[self.negative]
        valid = ok[self.positive] & ok[self.negative]
        credit = np.where(valid, (positive > negative) + 0.5 * (positive == negative), 0.0)
        strict = valid & (positive > 0) & (negative <= 0)
        by_team = self.reduce(credit)
        both = self.reduce(strict)
        return {
            "concordance": float(by_team.mean()) if len(by_team) else None,
            "both_correct": float(both.mean()) if len(both) else None,
            "failed_pairs": int((~valid).sum()),
            "wins": int(((positive > negative) & valid).sum()),
            "ties": int(((positive == negative) & valid).sum()),
            "reversals": int(((positive < negative) & valid).sum()),
            "team_concordance": by_team.tolist(),
        }, by_team


def cohort(table, outputs, allow, arms, *, denominator=None, reliability=False, reference="context"):
    items = table.items
    labels = Counter(item.role for i, item in enumerate(items) if allow[i])
    y = np.array([study.ROLES.index(r.role) if r.role in study.ROLES else -1 for r in items])
    pairs = Matches(items, allow)
    if denominator is None:
        denominator = int(allow.sum())
    result = {}
    concordance = {}
    for arm in arms:
        available = model.supported(table, arm)
        values, concordance[arm] = pairs.evaluate(outputs[arm, 2][0], available)
        scores = {"paired": values}
        for classes in model.HEADS:
            z, t = outputs[arm, classes]
            scores[str(classes)] = classification(y[allow], z[allow], t[allow], available[allow],
                                                  denominator, reliability=reliability)
        result[arm] = scores
    contrasts = {arm: uncertainty(value - concordance[reference]) for arm, value in concordance.items()
                 if arm != reference}
    interventions = {}
    if "combined" in concordance:
        for arm in (model.BLANK, model.DONOR, model.SHIFT):
            if arm in concordance:
                interventions[arm] = uncertainty(concordance["combined"] - concordance[arm])
    changes = {}
    for classes in model.HEADS:
        eligible = allow & (y >= 0) & (y < classes)
        correct = {arm: (outputs[arm, classes][0].argmax(1) == y) & model.supported(table, arm) for arm in arms}
        before = correct[reference]
        changes[str(classes)] = {
            arm: {"gains": int((eligible & ~before & after).sum()),
                  "losses": int((eligible & before & ~after).sum())}
            for arm, after in correct.items() if arm != reference
        }
    return {"labels": dict(labels), "matching": pairs.support, "arms": result,
            "reference": reference, "delta_vs_reference": contrasts,
            "combined_minus_intervention": interventions, "changes_vs_reference": changes}


def breakdown(items):
    by_speaker = defaultdict(Counter)
    for item in items:
        by_speaker[opaque(item.speaker)][item.role] += 1
    return {"by_speaker": dict(by_speaker),
            "failures": dict(Counter(item.point.issue for item in items if item.point.issue))}


def report(tables, predictions):
    results = {}
    total = len(tables["offset"].items)
    survivors = {item.key for item in tables["landmark"].items}
    for clock in study.CLOCKS:
        table, outputs = tables[clock], predictions[clock]
        all_items = np.ones(len(table.items), bool)
        covered = np.array([item.point.overlap for item in table.items])
        held = np.array([item.validation for item in table.items])
        strata = {"overlap": covered, "no_overlap": ~covered, "validation": held, "additional": ~held}
        if clock == "offset":
            strata["landmark_survivors"] = np.array([item.key in survivors for item in table.items])
            require(int(strata["landmark_survivors"].sum()) == len(survivors), "changed survivor set")
        summary = cohort(table, outputs, all_items, model.arms(clock), denominator=total, reliability=True)
        detail = {name: cohort(table, outputs, mask, ("context", "combined")) for name, mask in strata.items()}
        if clock == "offset":
            detail["matched_cache"] = cohort(table, outputs, table.matched, model.CACHED,
                                             reference=model.CACHED[0], reliability=True)
        detail["donor_available"] = cohort(table, outputs, table.donor >= 0,
                                          (model.DONOR, "combined"), reference=model.DONOR)
        results[clock] = {"all": summary, "strata": detail, "support": table.coverage(),
                          "censored": total - len(table.items), **breakdown(table.items)}
    return results
