from __future__ import annotations

from functools import lru_cache
from itertools import product

import numpy as np

from scripts import v6_support_act as prior
from scripts import v6_support_act_fit as training
from scripts.v6_reasoning_acts_inputs import digest

MINI = (0.5, 1.0, 0.0)
BACKGROUND = (0.5, 0.0)
BIAS = (0.04, -0.04, 0.12)
OPTIONS = tuple(product(MINI, BACKGROUND, BIAS))
TEMPERATURE = 0.04


def normalize(rows):
    values = np.asarray(rows, np.float64)
    if values.ndim != 2 or not all(values.shape) or not np.isfinite(values).all():
        raise ValueError("Expected a nonempty matrix of sentence features")
    length = np.linalg.norm(values, axis=1, keepdims=True)
    return np.divide(values, length, where=length > 0, out=np.zeros_like(values))


class Keys:
    def __init__(self, nli, mini):
        self.semantic = prior.Features(nli)
        self.lexical = prior.Features(prior.p70.lexical)
        self.mini = lru_cache(maxsize=2048)(mini)

    def encode(self, units):
        sentence = normalize([self.mini(u) for u in units])
        evidence = normalize([self.semantic.unit(u)[0] for u in units])
        if sentence.shape != (len(units), 384) or evidence.shape != (
            len(units),
            prior.ROLE,
        ):
            raise ValueError("Sentence encoder shape changed")
        return sentence, evidence

    def bank(self, labels):
        units = sorted(labels)
        if {labels[u] for u in units} != {0, 1, 2, 3}:
            raise ValueError(
                "Expected direct, inverse, override and background training units"
            )
        role = np.maximum(np.array([labels[u] for u in units], np.int8) - 1, 0)
        mini, nli = self.encode(units)
        shuffled = np.random.default_rng(8101).permutation(role)
        return {"mini": mini, "nli": nli, "role": role, "shuffled": shuffled}


def margins(bank, query, roles="role"):
    m, n = query
    dense = np.einsum("ij,kj->ik", m, bank["mini"])
    evidence = np.einsum("ij,kj->ik", n, bank["nli"])
    target = bank[roles]
    results = []
    for weight in MINI:
        affinity = weight * dense + (1 - weight) * evidence
        ordinary, override, background = (
            affinity[:, target == k].max(axis=1) for k in range(3)
        )
        for penalty in BACKGROUND:
            negative = penalty * background
            gap = (override - negative).max() - (ordinary - negative).max()
            results.extend(gap + b for b in BIAS)
    return np.array(results)


def choose(scores, truth):
    if (
        truth.dtype != np.bool_
        or truth.shape != (len(scores),)
        or not truth.any()
        or truth.all()
        or scores.shape != (len(truth), len(OPTIONS))
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Incomplete override calibration grid")
    signed = np.where(truth, -1.0, 1.0)[:, None] * scores / TEMPERATURE
    loss = np.logaddexp(0.0, signed).mean(axis=0)
    return int(np.argmin(loss)), loss


def fit(keys, audit):
    panel = training.p70.training()
    examples = training.supervision(panel)
    grid = np.full((len(panel.messages), len(OPTIONS)), np.nan)
    folds = []
    for _, _, train, held in training.p70.folds(panel):
        bundles = set(panel.intervention[train])
        if (
            bundles.intersection(panel.intervention[~train])
            or np.isfinite(grid[held]).any()
        ):
            raise ValueError("Overlapping training or validation interventions")
        bank = keys.bank(training.units(examples.contrasts, bundles))
        scores = {}
        for i in np.flatnonzero(held):
            history = examples.histories[i]
            if history not in scores:
                scores[history] = margins(bank, keys.encode(history))
            grid[i] = scores[history]
        folds.append(digest({"train": train, "held": held}))
    train_id = digest(
        {
            "identities": training.original.identities(panel.messages),
            "actions": panel.actions,
            "modes": panel.mode,
            "factors": examples.factors,
        }
    )
    if train_id != audit["training"] or len(folds) != 66 or folds != audit["folds"]:
        raise ValueError("Training rows or excluded folds changed from P78")
    truth = panel.mode == 2
    best, loss = choose(grid, truth)
    bank = keys.bank(training.units(examples.contrasts, set(panel.intervention)))
    if len(bank["role"]) != audit["observations"]["units"]:
        raise ValueError("Training sentence population changed")
    arrays = bank | {"index": np.array([best], np.int64), "margins": grid}
    report = {
        "selection_only": True,
        "training": train_id,
        "folds": folds,
        "histories": len(panel.messages),
        "role_counts": np.bincount(bank["role"]).tolist(),
        "selected": best,
        "options": [
            {
                "mini": m,
                "penalty": p,
                "bias": b,
                "loss": float(loss[i]),
                "correct": int(((grid[:, i] > 0) == truth).sum()),
                "override_hits": int((grid[truth, i] > 0).sum()),
            }
            for i, (m, p, b) in enumerate(OPTIONS)
        ],
        "state_bytes": sum(v.nbytes for k, v in arrays.items() if k != "margins"),
    }
    return arrays, report


class Reader:
    def __init__(self, base, bank, index, keys):
        prior.validate(base)
        n = len(bank["role"])
        if (
            not 0 <= index < len(OPTIONS)
            or bank["mini"].shape != (n, 384)
            or bank["nli"].shape != (n, prior.ROLE)
            or any(not np.isfinite(bank[k]).all() for k in ("mini", "nli"))
            or bank["role"].shape != (n,)
            or set(bank["role"]) != {0, 1, 2}
            or not np.array_equal(
                bank["shuffled"], np.random.default_rng(8101).permutation(bank["role"])
            )
        ):
            raise ValueError("Invalid intervention bank or operating point")
        self.base = base
        self.bank = bank
        self.index = index
        self.keys = keys

    def _intent(self, history, control):
        role, direction = self.keys.semantic.history(history)
        weights = prior._softmax(prior._linear(role, self.base["factor.role"])[:, 0])
        polarity = prior._softmax(
            weights @ prior._linear(direction, self.base["factor.direction"])
        )
        query = self.keys.encode(history)

        def probabilities(labels):
            z = margins(self.bank, query, labels)[self.index] / TEMPERATURE
            normal = np.exp(-np.logaddexp(0.0, z))
            return np.append(normal * polarity, np.exp(-np.logaddexp(0.0, -z)))

        return probabilities("role"), probabilities("shuffled") if control else None

    def _read(self, messages, control):
        _, (history, local) = prior.p70.views(messages)
        mode, alternative = self._intent(history, control)
        features = self.keys.semantic.local(local) if local else None
        facts = (
            prior.read_facts(self.base, "factor", features)
            if local
            else np.full(2, 0.5)
        )
        return prior.Reading(mode, facts, bool(local)), alternative, features

    def predict(self, messages):
        reading, _, _ = self._read(messages, False)
        return reading.scores(self.base)

    def all(self, messages):
        reading, wrong, features = self._read(messages, True)
        scores = reading.scores(self.base)
        if not reading.available:
            return reading, dict.fromkeys(prior.ARMS, scores)
        table = self.base["emissions"]
        literal = prior.read(self.base, messages, self.keys.lexical, "lexical")
        return reading, {
            "factor": scores,
            "lexical": literal.scores(self.base),
            "shuffled": prior.compose(table, wrong, reading.facts.prod()),
            "collapsed": prior.compose(
                table, reading.mode, prior.direct_support(self.base, features)
            ),
            "no_polarity": prior.compose(
                table, prior.without_polarity(reading.mode), reading.facts.prod()
            ),
        }
