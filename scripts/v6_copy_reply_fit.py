from __future__ import annotations

from array import array
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from scripts import v6_copy_reply as model
from scripts import v6_copy_reply_training as teacher


def _sigmoid(x):
    return np.exp(-np.logaddexp(0.0, -x))


def crf(emission, transition):
    left = np.empty_like(emission)
    left[:, 0] = emission[:, 0]
    for j in range(1, emission.shape[1]):
        last = left[:, j - 1]
        left[:, j] = emission[:, j] + np.logaddexp(0, last + transition) - np.logaddexp(0, last)
    log_z = np.logaddexp(0.0, left).sum(axis=1)
    expected = np.empty_like(emission)
    right = 0.0
    for j in reversed(range(emission.shape[1])):
        expected[:, j] = _sigmoid(left[:, j] + right)
        tail = emission[:, j] + right
        right = np.logaddexp(0, tail + transition) - np.logaddexp(0, tail)
    adjacent = (_sigmoid(left[:, :-1] + transition) * expected[:, 1:]).sum(axis=1)
    return log_z, expected, adjacent


def _adjacent(paths):
    return (paths[..., :-1] * paths[..., 1:]).sum(axis=-1)


def tag_loss(emission, transition, labels, pairs, wrong, contrast):
    log_z, expected, adjacent = crf(emission, transition)
    gold_adjacent = _adjacent(labels)
    score = np.where(labels, emission, 0.0).sum(axis=1) + gold_adjacent * transition
    loss = (log_z - score).mean()
    d_emission = (expected - labels) / len(labels)
    d_transition = (adjacent - gold_adjacent).mean()
    if contrast:
        rival_adjacent = _adjacent(wrong)
        rival = np.where(wrong, emission[pairs], 0.0).sum(axis=1) + rival_adjacent * transition
        gap = 1 + rival - score[pairs]
        loss += 0.5 * np.logaddexp(0.0, gap).mean()
        penalty = (0.5 / len(pairs)) * _sigmoid(gap)
        np.add.at(d_emission, pairs, penalty[:, None] * (wrong - labels[pairs]))
        d_transition += penalty @ (rival_adjacent - gold_adjacent[pairs])
    return loss, d_emission, d_transition


@dataclass(frozen=True, slots=True)
class TagBatch:
    common: frozenset[str]
    features: dict[str, int]
    rows: np.ndarray
    columns: np.ndarray
    valid: np.ndarray
    labels: np.ndarray
    pairs: np.ndarray
    wrong: np.ndarray

    def objective(self, weights, contrast):
        scores = np.bincount(self.rows, weights=weights[self.columns], minlength=self.labels.size)
        scores[~self.valid.ravel()] = -np.inf
        loss, grad, transition = tag_loss(
            scores.reshape(self.labels.shape), weights[-1], self.labels, self.pairs, self.wrong, contrast,
        )
        result = np.bincount(self.columns, weights=grad.ravel()[self.rows], minlength=len(weights))
        result[-1] = transition
        return loss, result


def tag_batch(labels):
    common = teacher.common_words(labels)
    words = [model.tokens((r.prior,)) for r in labels]
    width = max(map(len, words))
    features = {}
    rows, columns = array("i"), array("i")
    valid = np.zeros((len(labels), width), bool)
    gold = np.zeros(valid.shape, np.float64)
    pairs, wrong = [], []
    for i, (tokens, label) in enumerate(zip(words, labels, strict=True)):
        valid[i, :len(tokens)] = True
        gold[i, list(label.selected)] = 1
        for foil in label.foils:
            rival = np.zeros(width, np.float64)
            rival[list(foil)] = 1
            pairs.append(i)
            wrong.append(rival)
        for j, row in enumerate(model.evidence_features(tokens, common)):
            rows.extend([i * width + j] * len(row))
            columns.extend(features.setdefault(name, len(features)) for name in row)
    pairs = np.asarray(pairs, dtype=np.intp)
    wrong = np.stack(wrong)
    if (gold[~valid] != 0).any() or (wrong[~valid[pairs]] != 0).any():
        raise ValueError("Evidence outside training history")
    return TagBatch(common, features, np.asarray(rows), np.asarray(columns), valid, gold, pairs, wrong)


def _normalize(logits):
    maximum = logits.max(axis=1)
    if not np.isfinite(maximum).all():
        raise ValueError("Empty or nonfinite training context")
    terms = np.exp(logits - maximum[:, None])
    total = terms.sum(axis=1)
    return maximum + np.log(total), terms / total[:, None]


def generation_loss(logits, counts, rivals, contrast):
    z, predictions = _normalize(logits)
    mass = counts.sum(axis=1)
    allowed = counts > 0
    if not np.isfinite(logits[allowed]).all() or (rivals & allowed).any():
        raise ValueError("Invalid next-operation support")
    loss = (z @ mass - (counts[allowed] @ logits[allowed])) / mass.sum()
    gradient = (predictions * mass[:, None] - counts) / mass.sum()
    if contrast:
        active = rivals.any(axis=1)
        good, p_good = _normalize(np.where(allowed[active], logits[active], -np.inf))
        bad, p_bad = _normalize(np.where(rivals[active], logits[active], -np.inf))
        gap = 1 + bad - good
        loss += 0.5 * np.logaddexp(0.0, gap).mean()
        gradient[active] += (0.5 / len(gap)) * _sigmoid(gap)[:, None] * (p_bad - p_good)
    return loss, gradient


@dataclass(frozen=True, slots=True)
class GenerationBatch:
    vocabulary: tuple[str, ...]
    contexts: dict[str, int]
    design: np.ndarray
    counts: np.ndarray
    rivals: np.ndarray
    valid: np.ndarray

    def objective(self, weights, contrast):
        logits = self.design @ weights
        logits[~self.valid] = -np.inf
        loss, grad = generation_loss(logits, self.counts, self.rivals, contrast)
        return loss, self.design.T @ grad


def _demonstrations(examples, margins):
    for example, margin in zip(examples, margins, strict=True):
        sign = model.strength(margin, False)
        for text in example.targets:
            yield teacher.demonstrate(example.label, text), len(example.label.selected), sign


def generation_batch(examples, margins):
    demos = tuple(_demonstrations(examples, margins))
    vocabulary = model.SPECIAL + tuple(sorted({piece for ops, _, _ in demos for piece in ops if piece.startswith("=")}))
    indices = model.index(vocabulary)
    grouped = defaultdict(Counter)
    for ops, total, sign in demos:
        history, cursor = model.START, 0
        for operation in ops:
            op = indices[operation]
            grouped[history, model.progress(cursor, total), sign][op] += 1
            history = history[1], op
            cursor += int(0 < op < len(model.SPECIAL))
        if cursor != total:
            raise ValueError("Unconsumed training evidence")
    contexts = model.index(sorted({k for h, p, _ in grouped for k in model.context(h, p)}))
    design = np.zeros((len(grouped), 2 * len(contexts)), np.float64)
    counts = np.zeros((len(grouped), len(vocabulary)), np.float64)
    valid = np.ones(counts.shape, bool)
    rivals = np.zeros_like(valid)
    for i, ((history, phase, sign), outputs) in enumerate(grouped.items()):
        rows = [contexts[key] for key in model.context(history, phase)]
        design[i, rows] = 1
        design[i, [r + len(contexts) for r in rows]] = sign
        for op, count in outputs.items():
            counts[i, op] = count
        for (past, status, action), alternatives in grouped.items():
            opposite = phase == status and sign != action
            absence = (phase == "empty") != (status == "empty") and sign == action
            if past == history and (opposite or absence):
                rivals[i, list(alternatives)] = True
        if phase in ("empty", "spent"):
            valid[i, 1:len(model.SPECIAL)] = False
        else:
            rivals[i, model.EOS] = True
    rivals &= valid & (counts == 0)
    if not rivals.any():
        raise ValueError("Missing contrastive contexts")
    return GenerationBatch(vocabulary, contexts, design, counts, rivals, valid)


def optimize(batch, shape, contrast):
    params = np.zeros(shape, np.float64)
    first, second = np.zeros_like(params), np.zeros_like(params)
    history = []
    for step in range(1, 101):
        loss, gradient = batch.objective(params, contrast)
        loss += 0.00005 * np.square(params).sum()
        gradient += 0.0001 * params
        if not np.isfinite(loss) or not np.isfinite(gradient).all():
            raise ValueError("Nonfinite copy model objective")
        history.append(float(loss))
        first = 0.9 * first + 0.1 * gradient
        second = 0.999 * second + 0.001 * np.square(gradient)
        params -= (0.05 / (1 - 0.9 ** step)) * first / (np.sqrt(second / (1 - 0.999 ** step)) + 1e-8)
    return params, {"steps": len(history), "first": history[0], "last_before_update": history[-1]}


def fit(margins):
    p43, p46, examples = teacher.training()
    if margins.shape != (len(examples),) or margins.dtype != np.float32 or not np.isfinite(margins).all():
        raise ValueError("Expected the pinned training attention mean")
    tags = tag_batch(p43 + p46)
    decoder = generation_batch(examples, margins)
    action_rows = [(m > 0) == r.permission for m, r in zip(margins, examples, strict=True) if r.permission is not None]
    stats = {
        "p43_priors": len(p43), "p46_priors": len(p46), "p46_pairs": len(tags.pairs),
        "p46_prompts": len(examples), "p46_replies": 2 * len(examples),
        "saved": len(action_rows), "reader_errors_retained": int(len(action_rows) - sum(action_rows)),
        "contexts": len(decoder.counts), "vocabulary": len(decoder.vocabulary),
        "rival_contexts": int(decoder.rivals.any(axis=1).sum()), "next_operations": int(decoder.counts.sum()),
        "word_features": len(tags.features), "common_words": len(tags.common),
        "emission_parameters": int(decoder.design.shape[1] * len(decoder.vocabulary)),
        "tag_parameters": len(tags.features) + 1,
    }
    states = {}
    for name in ("ce", "contrast"):
        contrast = name == "contrast"
        theta, crf_stats = optimize(tags, (len(tags.features) + 1,), contrast)
        weights, decoder_stats = optimize(decoder, (decoder.design.shape[1], len(decoder.vocabulary)), contrast)
        states[name] = model.State(tags.common, tags.features, theta, decoder.vocabulary, decoder.contexts, weights)
        stats[name] = {"evidence": crf_stats, "realizer": decoder_stats}
    return states, stats
