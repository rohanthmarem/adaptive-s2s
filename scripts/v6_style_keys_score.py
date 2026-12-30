from __future__ import annotations

import re
from dataclasses import dataclass, replace

import numpy as np

from scripts.reasoning_direct_store import parse, require
from scripts.reasoning_styletalk_model import NAMES, features
from scripts.v6_style_keys import (
    ARMS, CUTS, ORACLES, Keys, categorical, derangement, keys, normalized, readout, vectorize,
)
from scripts.v6_style_keys_data import Answers, Queries, Training


EPS = 1e-10
GATE = ("soft", "emotion", "speed", "duration", "low", "additive", "shuffled", "within_emotion")


def truth_keys(state, x, styles):
    targets = np.split(categorical(styles), CUTS, axis=1)
    blocks = {"true_" + k: normalized(y, state["scale_true_" + k])
              for k, y in zip(NAMES, targets, strict=True)}
    return replace(x, blocks=x.blocks | blocks)


def donors(x: Keys, answers: Answers):
    order, ok = derangement(answers.roots, answers.styles[:, 0], x.valid)
    target = replace(x, posterior=x.posterior[order], blocks={k: a[order] for k, a in x.blocks.items()}, valid=ok)
    contexts = np.zeros_like(x.context)
    pairs = answers.pairs
    counts = np.zeros(len(pairs), int)
    for i, (a, b) in enumerate(pairs):
        if not x.valid[a]:
            continue
        choices = []
        for step in range(1, len(pairs)):
            row = pairs[(i + step) % len(pairs), 0]
            if x.valid[row] and answers.roots[row] != answers.roots[a]:
                choices.append(row)
                if len(choices) == 8:
                    break
        if choices:
            contexts[[a, b]] = x.context[choices].mean(axis=0)
            counts[i] = len(choices)
    valid = np.zeros_like(x.valid)
    valid[pairs] = (counts > 0)[:, None]
    return target, replace(x, context=contexts, valid=valid), counts


@dataclass(frozen=True)
class Result:
    margin: np.ndarray
    eligible: np.ndarray

    @property
    def both(self):
        return (self.margin > EPS).all(axis=1).astype(int)

    @property
    def assignment(self):
        return self.margin.sum(axis=1)

    def metrics(self):
        total = self.assignment
        return {
            "dyads": len(total), "eligible": int(self.eligible.sum()), "both": int(self.both.sum()),
            "turns": int((self.margin > EPS).sum()), "assignment": int((total > EPS).sum()),
            "assignment_ties": int((np.abs(total) <= EPS).sum()),
            "turn_ties": int((np.abs(self.margin) <= EPS).sum()),
            "mean_margin": float(self.margin.mean()), "mean_sum": float(total.mean()),
        }


def evaluate(forecast, references, pairs, valid):
    require(forecast.shape == references.shape and np.isfinite(forecast).all(), "forecast_layout")
    a, b = pairs.T
    l, r = references[a], references[b]
    p, q = forecast[a], forecast[b]
    delta = l - r
    ok = valid[pairs].all(axis=1) & l.any(axis=1) & r.any(axis=1) & (np.abs(delta).max(axis=1) > EPS)
    margin = np.column_stack(((p * delta).sum(axis=1), -(q * delta).sum(axis=1)))
    own = np.column_stack(((p * l).sum(axis=1), (q * r).sum(axis=1)))
    alternate = np.column_stack(((p * r).sum(axis=1), (q * l).sum(axis=1)))
    require(np.allclose(margin, own - alternate, atol=1e-12, rtol=1e-10)
            and np.allclose(margin.sum(axis=1), ((p - q) * delta).sum(axis=1), atol=1e-12, rtol=1e-10),
            "assignment_identity")
    margin[~ok] = 0
    return Result(margin, ok)


def intervals(roots, series):
    labels, group = np.unique(roots, return_inverse=True)
    totals = np.zeros((len(labels), len(series)))
    np.add.at(totals, group, np.column_stack(list(series.values())))
    counts = np.bincount(group)
    rng = np.random.Generator(np.random.PCG64(308011))
    draw = rng.integers(0, len(labels), size=(10000, len(labels)))
    weights = np.zeros(draw.shape, int)
    np.add.at(weights, (np.arange(len(draw))[:, None], draw), 1)
    samples = (weights @ totals) / (weights @ counts)[:, None]
    limits = np.quantile(samples, [0.025, 0.975], axis=0)
    return {key: {"mean": float(np.mean(values)), "low": float(lo), "high": float(hi)}
            for (key, values), (lo, hi) in zip(series.items(), limits.T, strict=True)}


def axes_metrics(prediction, styles, valid):
    require(prediction.shape == (len(valid), 11) and np.isfinite(prediction).all()
            and not prediction[~valid].any(), "invalid_posteriors")
    metrics = {}
    for name, p, labels in zip(NAMES, np.split(prediction, CUTS, axis=1), styles.T, strict=True):
        scores = p[valid]
        require((scores >= 0).all() and np.allclose(scores.sum(axis=1), 1.0), "posterior_simplex")
        correct = int((scores.argmax(axis=1) == labels[valid]).sum())
        loss = np.square(scores - np.eye(scores.shape[1])[labels[valid]]).sum(axis=1)
        metrics[name] = {
            "rows": len(valid), "usable": len(scores), "correct": correct,
            "accuracy_all": correct / len(valid), "accuracy_usable": correct / len(scores) if len(scores) else None,
            "brier_usable": float(loss.mean()) if len(scores) else None,
        }
    return metrics


def novelty(train, held, coverage, dictionary):
    seen = {k for item in train for k in features(item) if len(k) == 2}
    retained = {tuple(k) for k in parse(dictionary.tobytes()) if len(k) == 2}
    counts = [(k, n) for item in held for k, n in features(item).items() if len(k) == 2]
    words = [(k, n) for k, n in counts if re.search(r"\w", k[1])]
    return {
        "tokens": sum(n for _, n in counts), "seen_tokens": sum(n for k, n in counts if k in seen),
        "words": sum(n for _, n in words), "seen_words": sum(n for k, n in words if k in seen),
        "retained_words": sum(n for k, n in words if k in retained),
        "retained_vocabulary_features": coverage,
    }


def strata(queries, answers, results):
    a, b = answers.pairs.T
    same = answers.styles[a] == answers.styles[b]
    same_emotion = same[:, 0]
    audio = queries.valid[a]
    current = results["full"]
    masks = {
        "all": np.ones(len(a), bool), "old_ancestry_touches_singleton": answers.prior_overlap,
        "expanded_touches_singleton": answers.expanded_overlap,
        "excluding_all_singleton_overlap": ~answers.expanded_overlap,
        "excluding_pilot_components": ~answers.pilot,
        "isolated_nonpilot": ~(answers.expanded_overlap | answers.pilot),
        "usable_only": current.eligible, "within_emotion": same_emotion,
        "within_emotion_changed_speed": same_emotion & ~same[:, 1],
        "within_emotion_changed_volume": same_emotion & ~same[:, 2],
        "changed_emotion": ~same_emotion,
        "identical_duration": audio & (queries.audio[a, 0] == queries.audio[b, 0]),
        "swap_eligible": results["within_emotion"].eligible,
        "context_eligible": results["other_context"].eligible,
    }
    return {
        name: {
            "n": int(mask.sum()), "audio": int(audio[mask].sum()), "usable": int(current.eligible[mask].sum()),
            "both": {arm: int(result.both[mask].sum()) for arm, result in results.items()},
        }
        for name, mask in masks.items()
    }


def synthesis(roots, results, panels):
    full = results["full"]
    joint = results["other_context"].eligible
    interaction = np.where(joint, full.assignment - results["soft"].assignment
                           - results["other_context"].assignment + results["other_context_soft"].assignment, 0.0)
    effects = {arm: full.both - result.both for arm, result in results.items() if arm != "full"}
    effects["true_full_minus_true_style"] = results["true_full"].both - results["true_style"].both
    ci = intervals(roots, effects | {"interaction": interaction})
    comparisons = {
        name: ci[name] | {"wins": int((delta > 0).sum()), "losses": int((delta < 0).sum())}
        for name, delta in effects.items()
    }
    isolated = panels["isolated_nonpilot"]
    swapped = panels["swap_eligible"]
    checks = {
        "paired_lower95_vs_" + name: bool(results[name].eligible.any() and ci[name]["low"] > 0) for name in GATE
    }
    checks.update({
        "context_interaction": bool(joint.any() and ci["interaction"]["low"] > 0),
        "true_style_increment": bool(results["true_full"].eligible.any() and ci["true_full_minus_true_style"]["mean"] > 0),
        "swap_common": swapped["n"] > 0 and swapped["both"]["full"] > swapped["both"]["within_emotion"],
        "isolated_nonpilot": isolated["usable"] > 0 and isolated["both"]["full"] > isolated["both"]["soft"],
    })
    return {
        "components": len(set(roots)), "dyads": len(roots), "pointwise_full_minus_control": {
            k: comparisons[k] for k in results if k != "full"
        },
        "true_full_minus_true_style": comparisons["true_full_minus_true_style"],
        "interaction": ci["interaction"] | {"eligible": int(joint.sum())}, "checks": checks,
        "supports_followup": all(checks.values()), "promotion": False, "deployment": False,
    }


def score(state, training: Training, queries: Queries, answers: Answers, forecasts):
    answers.check(queries)
    require(not (set(answers.roots) & set(training.roots))
            and not (set(queries.ids) & set(training.queries.ids)), "training_overlap")
    require(set(forecasts) == {"posterior", *ARMS}, "blind_arms")
    x = keys(state, queries)
    require(np.array_equal(x.posterior, forecasts["posterior"]), "posterior_drift")
    y, reply_coverage = vectorize(answers.replies, state["reply_terms"], state["reply_idf"])
    y = y.toarray()
    _, context_coverage = vectorize(queries.words, state["context_terms"], state["context_idf"])
    pairs = answers.pairs
    a, b = pairs.T
    roots = [answers.roots[i] for i in a]
    results = {arm: evaluate(forecasts[arm], y, pairs, queries.valid) for arm in ARMS}
    oracle = truth_keys(state, x, answers.styles)
    for arm in ORACLES:
        results[arm] = evaluate(readout(state, oracle, arm), y, pairs, queries.valid)
    rotated, other, counts = donors(x, answers)
    results["within_emotion"] = evaluate(readout(state, rotated, "full"), y, pairs, rotated.valid)
    results["other_context"] = evaluate(readout(state, other, "full"), y, pairs, other.valid)
    results["other_context_soft"] = evaluate(readout(state, other, "soft"), y, pairs, other.valid)
    exchanged = np.arange(len(queries.ids))
    exchanged[a], exchanged[b] = b, a
    results["pair_swap"] = evaluate(forecasts["full"][exchanged], y, pairs, queries.valid)
    require(np.allclose(results["pair_swap"].margin, -results["full"].margin[:, ::-1], atol=1e-12)
            and not results["text"].both.any() and not results["no_audio"].margin.any()
            and np.all(np.abs(results["text"].assignment) <= EPS), "control_parity")
    constant = replace(x, blocks={k: np.repeat(u[:1], len(x.valid), axis=0) for k, u in x.blocks.items()})
    frozen = evaluate(readout(state, constant, "full"), y, pairs, queries.valid)
    require(not frozen.both.any() and np.all(np.abs(frozen.assignment) <= EPS), "constant_audio_direction")
    panels = strata(queries, answers, results)
    return {
        "arms": {k: v.metrics() for k, v in results.items()},
        "sensitivity": panels,
        "inference": synthesis(roots, results, panels),
        "controls": {
            "constant_audio_both": int(frozen.both.sum()), "swapped_direction_verified": True,
            "within_emotion_donor_rows": int(rotated.valid.sum()),
            "other_context_donors": np.bincount(counts, minlength=9).tolist(),
            "audio_missing_pairs": int((~queries.valid[a]).sum()),
            "oov_reference_pairs": int((~y.any(axis=1)[pairs].all(axis=1)).sum()),
            "indistinct_reference_pairs": int((np.abs(y[a] - y[b]).max(axis=1) <= EPS).sum()),
        },
        "style": axes_metrics(forecasts["posterior"], answers.styles, queries.valid),
        "reference": novelty(training.replies, answers.replies, reply_coverage, state["reply_terms"]),
        "context": novelty(training.queries.words, queries.words, context_coverage, state["context_terms"]),
        "scope": "public_train_only_reused_reference_discrimination",
    }
